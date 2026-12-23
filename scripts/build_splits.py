import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

from datasketch import MinHashLSH
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

try:
    from scripts.audit_raw_pool import (
        LEXICAL_PATTERNS,
        REDIRECT_RE,
        build_minhash,
        has_unicode_obfuscation_signal,
        is_empty_or_invisible,
    )
except ImportError:
    from audit_raw_pool import (
        LEXICAL_PATTERNS,
        REDIRECT_RE,
        build_minhash,
        has_unicode_obfuscation_signal,
        is_empty_or_invisible,
    )

ANNOTATION_COLUMNS = [
    "comment_id",
    "lang",
    "text_raw",
    "label",
    "obfuscation_family",
    "obfuscation_components",
    "hard_neg_type",
    "notes",
]

FORBIDDEN_ANNOTATION_COLUMNS = {
    "video_id",
    "author_hash",
    "category",
    "published_at",
    "updated_at",
    "signal_bucket",
    "region",
    "wave",
    "like_count",
}

SPLIT_INDEX_COLUMNS = [
    "comment_id",
    "lang",
    "split",
    "author_hash",
    "signal_bucket",
    "published_at",
]


def load_and_dedup(
    input_path: Path,
    lsh_threshold: float,
) -> Tuple[Dict[str, List[Dict]], Dict[str, int]]:
    print(f"[LOAD] Reading {input_path}...", flush=True)
    raw_records: List[Dict] = []
    empty_dropped = 0

    with input_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if is_empty_or_invisible(rec.get("text_raw", "")):
                empty_dropped += 1
                continue
            raw_records.append(rec)
            if line_idx % 50000 == 0:
                print(f"[LOAD] Scanned {line_idx:,} lines...", flush=True)

    # Sort ascending by published_at so exact dedup preserves earliest occurrence.
    raw_records.sort(key=lambda r: (r.get("published_at") or "", r.get("comment_id") or ""))

    seen_cids: Set[str] = set()
    seen_texts: Set[str] = set()
    exact_cid_dups = 0
    exact_text_dups = 0
    by_lang_candidates: Dict[str, List[Dict]] = defaultdict(list)

    for rec in raw_records:
        cid = rec["comment_id"]
        text = rec["text_raw"]
        if cid in seen_cids:
            exact_cid_dups += 1
            continue
        seen_cids.add(cid)
        if text in seen_texts:
            exact_text_dups += 1
            continue
        seen_texts.add(text)
        by_lang_candidates[rec.get("lang", "unknown")].append(rec)

    unique_by_lang: Dict[str, List[Dict]] = {}
    near_dups_total = 0

    for lang, recs in sorted(by_lang_candidates.items()):
        lsh = MinHashLSH(threshold=lsh_threshold, num_perm=64)
        kept: List[Dict] = []
        near_dups = 0
        total_lang = len(recs)

        for idx, rec in enumerate(recs):
            mh = build_minhash(rec["text_raw"])
            if lsh.query(mh):
                near_dups += 1
            else:
                lsh.insert(f"{lang}_{idx}", mh)
                kept.append(rec)

            if (idx + 1) % 10000 == 0 or (idx + 1) == total_lang:
                print(
                    f"[DEDUP {lang.upper()}] {idx + 1:,}/{total_lang:,} "
                    f"| unique={len(kept):,} | near_dup={near_dups:,}",
                    flush=True,
                )

        unique_by_lang[lang] = kept
        near_dups_total += near_dups

    stats = {
        "raw_non_empty": len(raw_records),
        "empty_dropped": empty_dropped,
        "exact_cid_dups": exact_cid_dups,
        "exact_text_dups": exact_text_dups,
        "minhash_near_dups": near_dups_total,
    }
    return unique_by_lang, stats


def assign_signal_bucket(text: str, lang: str) -> str:
    lex_re = LEXICAL_PATTERNS.get(lang, LEXICAL_PATTERNS["en"])
    if REDIRECT_RE.search(text):
        return "redirect"
    if has_unicode_obfuscation_signal(text):
        return "unicode_anomaly"
    if lex_re.search(text):
        return "lexical"
    return "random_baseline"


def mine_train_val_candidates(
    train_pool: List[Dict],
    lang: str,
    target_size: int,
    rng: random.Random,
) -> List[Dict]:
    if len(train_pool) <= target_size:
        out = []
        for rec in train_pool:
            item = dict(rec)
            item["signal_bucket"] = assign_signal_bucket(rec["text_raw"], lang)
            out.append(item)
        return out

    buckets: Dict[str, List[Dict]] = defaultdict(list)
    for rec in train_pool:
        bucket = assign_signal_bucket(rec["text_raw"], lang)
        item = dict(rec)
        item["signal_bucket"] = bucket
        buckets[bucket].append(item)

    quotas = {
        "lexical": int(round(target_size * 0.25)),
        "unicode_anomaly": int(round(target_size * 0.25)),
        "redirect": int(round(target_size * 0.15)),
    }

    selected: List[Dict] = []
    selected_ids: Set[str] = set()

    for bname, quota in quotas.items():
        pool = buckets[bname]
        picked = rng.sample(pool, min(quota, len(pool)))
        for item in picked:
            selected.append(item)
            selected_ids.add(item["comment_id"])

    remaining_needed = target_size - len(selected)
    if remaining_needed > 0:
        rand_pool = [r for r in buckets["random_baseline"] if r["comment_id"] not in selected_ids]
        picked_rand = rng.sample(rand_pool, min(remaining_needed, len(rand_pool)))
        for item in picked_rand:
            selected.append(item)
            selected_ids.add(item["comment_id"])

    remaining_needed = target_size - len(selected)
    if remaining_needed > 0:
        leftover = [
            item
            for b_list in buckets.values()
            for item in b_list
            if item["comment_id"] not in selected_ids
        ]
        for item in rng.sample(leftover, min(remaining_needed, len(leftover))):
            selected.append(item)
            selected_ids.add(item["comment_id"])

    rng.shuffle(selected)
    return selected


def split_train_val_author_disjoint(
    candidates: List[Dict],
    seed: int,
) -> Tuple[List[Dict], List[Dict]]:
    if not candidates:
        return [], []

    groups = [r.get("author_hash") or f"anon_{r['comment_id']}" for r in candidates]
    unique_groups = set(groups)
    if len(unique_groups) < 2:
        raise ValueError("Cannot perform author-disjoint Train/Val split with < 2 unique authors.")

    y = [r.get("signal_bucket", "random_baseline") for r in candidates]

    if len(unique_groups) >= 5:
        try:
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            train_idx, val_idx = next(sgkf.split(candidates, y, groups))
            if len(train_idx) > 0 and len(val_idx) > 0:
                return [candidates[i] for i in train_idx], [candidates[i] for i in val_idx]
        except ValueError:
            pass

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, val_idx = next(gss.split(candidates, y, groups))
    return [candidates[i] for i in train_idx], [candidates[i] for i in val_idx]


def sample_hard_neg_candidates(
    holdout_rem: List[Dict],
    lang: str,
    per_subtype: int,
    rng: random.Random,
) -> List[Dict]:
    lex_re = LEXICAL_PATTERNS.get(lang, LEXICAL_PATTERNS["en"])
    benign_unicode_pool: List[Dict] = []
    anti_lex_pool: List[Dict] = []

    for rec in holdout_rem:
        text = rec["text_raw"]
        has_non_ascii = rec.get("has_non_ascii", any(ord(c) > 127 for c in text))
        lex_hit = bool(lex_re.search(text))
        redir_hit = bool(REDIRECT_RE.search(text))
        uni_hit = has_unicode_obfuscation_signal(text)

        if has_non_ascii and not lex_hit and not redir_hit and not uni_hit:
            item = dict(rec)
            item["signal_bucket"] = "hn_benign_unicode"
            benign_unicode_pool.append(item)
        elif lex_hit:
            item = dict(rec)
            item["signal_bucket"] = "hn_lexical_overlap"
            anti_lex_pool.append(item)

    picked_benign = rng.sample(benign_unicode_pool, min(per_subtype, len(benign_unicode_pool)))
    picked_lex = rng.sample(anti_lex_pool, min(per_subtype, len(anti_lex_pool)))
    combined = picked_benign + picked_lex
    rng.shuffle(combined)
    return combined


def sample_stratified_kappa(
    test_rows: List[Dict],
    hn_rows: List[Dict],
    kappa_size: int,
    rng: random.Random,
) -> List[Dict]:
    total = len(test_rows) + len(hn_rows)
    if total == 0:
        return []
    target = min(kappa_size, total)
    n_hn = min(len(hn_rows), max(1, round(target * (len(hn_rows) / total)))) if hn_rows else 0
    n_test = min(len(test_rows), target - n_hn)
    if n_test + n_hn < target:
        n_hn = min(len(hn_rows), target - n_test)

    picked = rng.sample(test_rows, n_test) + rng.sample(hn_rows, n_hn)
    rng.shuffle(picked)
    return picked


def write_annotation_csv(path: Path, records: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_COLUMNS)
        writer.writeheader()
        for rec in records:
            row = {
                "comment_id": rec["comment_id"],
                "lang": rec["lang"],
                "text_raw": rec["text_raw"],
                "label": "",
                "obfuscation_family": "",
                "obfuscation_components": "",
                "hard_neg_type": "",
                "notes": "",
            }
            assert not (FORBIDDEN_ANNOTATION_COLUMNS & set(row.keys()))
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2: Global dedup, Partition Lock, and annotation export.")
    parser.add_argument("--input", type=Path, default=Path("data/raw_comments_utf8.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lsh-threshold", type=float, default=0.85)
    parser.add_argument("--test-tail-frac", type=float, default=0.15)
    parser.add_argument("--test-size", type=int, default=1500)
    parser.add_argument("--train-val-size", type=int, default=3500)
    parser.add_argument("--hn-candidates-per-subtype", type=int, default=400)
    parser.add_argument("--kappa-size", type=int, default=400)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input JSONL not found: {args.input}")

    rng = random.Random(args.seed)
    unique_by_lang, dedup_stats = load_and_dedup(args.input, args.lsh_threshold)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir = args.output_dir / "annotation_sheets"
    meta_dir = args.output_dir / "metadata"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    ssl_records_all: List[Dict] = []
    split_index_rows: List[Dict] = []
    manifest_langs: Dict[str, Dict] = {}

    for lang, recs in sorted(unique_by_lang.items()):
        if lang not in {"id", "en"}:
            print(f"[SKIP] Ignoring non-target language '{lang}' ({len(recs)} rows)", flush=True)
            continue

        # Chronological sort before temporal Partition Lock.
        recs_sorted = sorted(recs, key=lambda r: (r.get("published_at") or "", r["comment_id"]))
        n_total = len(recs_sorted)
        n_tail = max(1, int(round(n_total * args.test_tail_frac)))
        if n_tail >= n_total:
            raise ValueError(f"Language '{lang}' has too few unique records ({n_total}) to split.")

        raw_train_pool = recs_sorted[:-n_tail]
        holdout_pool = recs_sorted[-n_tail:]
        temporal_cutoff = holdout_pool[0].get("published_at")

        # Author-disjoint purge: remove any author appearing in Holdout from Train Pool.
        holdout_authors = {r["author_hash"] for r in holdout_pool if r.get("author_hash")}
        train_pool = [r for r in raw_train_pool if r.get("author_hash") not in holdout_authors]
        purged_authors = len(raw_train_pool) - len(train_pool)

        # Sample Natural Test Set (pure uniform random, 0% filtering).
        test_set = rng.sample(holdout_pool, min(args.test_size, len(holdout_pool)))
        for rec in test_set:
            rec = dict(rec)
            rec["signal_bucket"] = "natural_uniform"
        test_ids = {r["comment_id"] for r in test_set}

        holdout_rem = [r for r in holdout_pool if r["comment_id"] not in test_ids]
        hn_candidates = sample_hard_neg_candidates(holdout_rem, lang, args.hn_candidates_per_subtype, rng)

        # Multi-signal candidate mining strictly inside train_pool.
        train_val_candidates = mine_train_val_candidates(train_pool, lang, args.train_val_size, rng)
        train_rows, val_rows = split_train_val_author_disjoint(train_val_candidates, args.seed)

        kappa_rows = sample_stratified_kappa(test_set, hn_candidates, args.kappa_size, rng)

        # Hard leakage assertions per language.
        ssl_authors = {r["author_hash"] for r in train_pool if r.get("author_hash")}
        train_authors = {r["author_hash"] for r in train_rows if r.get("author_hash")}
        val_authors = {r["author_hash"] for r in val_rows if r.get("author_hash")}
        assert len(train_authors & val_authors) == 0, f"[{lang}] Author leakage between train and val!"
        assert len((train_authors | val_authors | ssl_authors) & holdout_authors) == 0, (
            f"[{lang}] Author leakage between train/ssl and holdout!"
        )

        train_texts = {r["text_raw"] for r in train_rows}
        val_texts = {r["text_raw"] for r in val_rows}
        ssl_texts = {r["text_raw"] for r in train_pool}
        holdout_texts = {r["text_raw"] for r in test_set} | {r["text_raw"] for r in hn_candidates}
        assert len(train_texts & val_texts) == 0, f"[{lang}] Exact text overlap between train and val!"
        assert len(ssl_texts & holdout_texts) == 0, f"[{lang}] Exact text overlap between train/ssl and holdout!"

        train_ids = {r["comment_id"] for r in train_rows}
        val_ids = {r["comment_id"] for r in val_rows}
        hn_ids = {r["comment_id"] for r in hn_candidates}
        assert not (train_ids & val_ids), f"[{lang}] comment_id overlap train/val!"
        assert not (test_ids & hn_ids), f"[{lang}] comment_id overlap test/hard_neg!"
        assert not ((train_ids | val_ids) & (test_ids | hn_ids)), f"[{lang}] comment_id overlap train_val/holdout!"

        # Write Golden-Rule annotation sheets.
        test_tagged = [{**r, "signal_bucket": "natural_uniform"} for r in test_set]
        train_val_tagged = train_rows + val_rows
        rng.shuffle(train_val_tagged)

        write_annotation_csv(sheets_dir / f"test_annotation_{lang}.csv", test_tagged)
        write_annotation_csv(sheets_dir / f"hard_neg_candidates_{lang}.csv", hn_candidates)
        write_annotation_csv(sheets_dir / f"train_val_candidates_{lang}.csv", train_val_tagged)
        write_annotation_csv(sheets_dir / f"kappa_blind_annotation_{lang}.csv", kappa_rows)

        ssl_records_all.extend(train_pool)

        for split_name, bucket_rows in [
            ("train", train_rows),
            ("val", val_rows),
            ("test", test_tagged),
            ("hard_neg_candidate", hn_candidates),
        ]:
            for r in bucket_rows:
                split_index_rows.append({
                    "comment_id": r["comment_id"],
                    "lang": lang,
                    "split": split_name,
                    "author_hash": r.get("author_hash") or "",
                    "signal_bucket": r.get("signal_bucket", ""),
                    "published_at": r.get("published_at") or "",
                })

        bucket_counts = Counter(r.get("signal_bucket", "") for r in train_val_tagged)
        hn_counts = Counter(r.get("signal_bucket", "") for r in hn_candidates)
        manifest_langs[lang] = {
            "unique_total": n_total,
            "holdout_pool_size": len(holdout_pool),
            "temporal_cutoff_utc": temporal_cutoff,
            "purged_from_train_by_author": purged_authors,
            "ssl_unlabeled_size": len(train_pool),
            "train_size": len(train_rows),
            "val_size": len(val_rows),
            "test_size": len(test_set),
            "hard_neg_candidates_size": len(hn_candidates),
            "hard_neg_breakdown": dict(hn_counts),
            "kappa_audit_size": len(kappa_rows),
            "train_val_signal_breakdown": dict(bucket_counts),
            "assertions_passed": True,
        }
        print(
            f"[LOCK {lang.upper()}] unique={n_total:,} -> ssl={len(train_pool):,} (purged={purged_authors:,}) "
            f"| train={len(train_rows):,}, val={len(val_rows):,}, test={len(test_set):,}, "
            f"hn_cand={len(hn_candidates):,}, kappa={len(kappa_rows):,}",
            flush=True,
        )

    ssl_path = args.output_dir / "ssl_unlabeled.jsonl"
    with ssl_path.open("w", encoding="utf-8") as f:
        for rec in ssl_records_all:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    index_path = meta_dir / "split_index.csv"
    with index_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(split_index_rows)

    manifest = {
        "input_file": str(args.input),
        "seed": args.seed,
        "lsh_threshold": args.lsh_threshold,
        "test_tail_frac": args.test_tail_frac,
        "dedup_stats": dedup_stats,
        "ssl_unlabeled_total": len(ssl_records_all),
        "languages": manifest_langs,
    }
    manifest_path = args.output_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved SSL corpus ({len(ssl_records_all):,} rows) -> {ssl_path}", flush=True)
    print(f"[DONE] Saved manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
