import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

YT_REPLY_ZW_PREFIX_RE = re.compile(r"^\u200b@\S+\s*")
INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]")
INVISIBLE_CHECK_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff\u00ad]")
MATH_ALPHANUM_RE = re.compile(r"[\U0001d400-\U0001d7ff]")
FULLWIDTH_RE = re.compile(r"[\uff01-\uff5e]")
CIRCLED_ENCLOSED_RE = re.compile(r"[\u2460-\u24ff\U0001f100-\U0001f1ff]")
COMBINING_MARKS_RE = re.compile(r"[\u0300-\u036f\u20dd-\u20e4]")
CYRILLIC_GREEK_RE = re.compile(r"[\u0400-\u04ff\u0370-\u03ff]")
NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04ff\u0370-\u03ff\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]"
)
KAOMOJI_RE = re.compile(r"[╯°□︵┻━ಠ_シツノつ]")

SPACED_RE = re.compile(r"(?:\b[A-Za-z0-9]{1,3}\s+){3,}[A-Za-z0-9]{1,3}\b")
DOTTED_RE = re.compile(r"\b(?:[A-Za-z0-9][.\-_/*]){3,}[A-Za-z0-9]\b")

ID_EXTRA_LEX_RE = re.compile(
    r"\b(?:judi|judol|slot|gacor|maxwin|togel|scatter|zeus|petir|rungkad|rungkat|boncos|depo|wd|jepe|rtp|pola|mahjong\s*ways|link\s*alternatif)\b",
    re.IGNORECASE,
)
BRAND_DIGITS_RE = re.compile(
    r"\b[A-Za-z]{3,12}(?:77|88|99|123|128|138|168|188|303|365|777|888|4d)\b",
    re.IGNORECASE,
)
HN_DISCOURSE_RE = {
    "id": re.compile(
        r"\b(?:judi|judol|slot|gacor|rungkad|penipu|scam|bot|mahjong|zeus|hero|buff|skin|diamond|maxwin|togel|depo)\b",
        re.IGNORECASE,
    ),
    "en": re.compile(
        r"\b(?:scam|bot|crypto|whatsapp|telegram|giveaway|phishing|fraud|impersonat\w*|casino|bitcoin|forex|hero|buff|skin|diamond|zeus|mahjong)\b",
        re.IGNORECASE,
    ),
}


LEXICAL_PATTERNS = {
    "id": re.compile(
        r"\b(sl[o0]t|g[a4]c[o0]r|m[a4]xw[i1]n|jud[o0]l|t[o0]g[e3]l|sc[a4]tt[e3]r|z[e3]us|p[o0]l[a4]\s*rtp|wd\s*l[a4]nc[a4]r|jp\s*p[a4]us|b[o0]n[u]s\s*n[e3]w\s*m[e3]mb[e3]r)\b",
        re.IGNORECASE,
    ),
    "en": re.compile(
        r"\b(wh[a4]ts[a4]pp|t[e3]l[e3]gr[a4]m|pr[o0]f\.|m[e3]nt[o0]r|rec[o0]v[e3]r(?:y|ed)?\s+(?:my|funds|crypto)|g[i1]v[e3][a4]w[a4]y|cl[a4][i1]m\s+\d+%?\s*b[o0]nus|c[a4]s[i1]n[o0]|f[o0]r[e3]x|cr[y1]pt[o0]\s+(?:adv[i1]s[o0]r|tr[a4]d[e3]r))\b",
        re.IGNORECASE,
    ),
}
REDIRECT_RE = re.compile(
    r"(cek\s*(?:bio|profil)|klik\s*profil|cari\s*di\s*g[ou]g[e]?l|dm\s*(?:me|now)|text\s*me\s*on|reach\s*out\s*on|t\.me/|wa\.me/|\+\d{1,3}[\s.-]?\d{3})",
    re.IGNORECASE,
)


def is_empty_or_invisible(text: str) -> bool:
    return len(INVISIBLE_RE.sub("", text).strip()) == 0


def has_catalog_unicode_obfuscation(text: str) -> bool:
    text_no_reply = YT_REPLY_ZW_PREFIX_RE.sub("", text)
    has_latin = bool(re.search(r"[A-Za-z]", text))
    return (
        bool(MATH_ALPHANUM_RE.search(text))
        or bool(FULLWIDTH_RE.search(text))
        or bool(CIRCLED_ENCLOSED_RE.search(text))
        or bool(COMBINING_MARKS_RE.search(text))
        or bool(INVISIBLE_CHECK_RE.search(text_no_reply))
        or (has_latin and bool(CYRILLIC_GREEK_RE.search(text)))
    )


def has_structural_obfuscation(text: str) -> bool:
    return bool(SPACED_RE.search(text)) or bool(DOTTED_RE.search(text))


def has_lexical_signal(text: str, lang: str) -> bool:
    lex_re = LEXICAL_PATTERNS.get(lang, LEXICAL_PATTERNS["en"])
    if lex_re.search(text):
        return True
    if lang == "id":
        return bool(ID_EXTRA_LEX_RE.search(text)) or bool(BRAND_DIGITS_RE.search(text))
    return False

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
    from datasketch import MinHashLSH

    try:
        from scripts.audit_raw_pool import build_minhash
    except ImportError:
        from audit_raw_pool import build_minhash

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
    if REDIRECT_RE.search(text):
        return "redirect"
    if has_catalog_unicode_obfuscation(text) or has_structural_obfuscation(text):
        return "unicode_anomaly"
    if has_lexical_signal(text, lang):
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

    from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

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
    hn_lex_re = HN_DISCOURSE_RE.get(lang, HN_DISCOURSE_RE["en"])
    styled_benign_pool: List[Dict] = []
    emoji_benign_pool: List[Dict] = []
    anti_lex_pool: List[Dict] = []

    for rec in holdout_rem:
        text = rec["text_raw"]
        text_no_reply = YT_REPLY_ZW_PREFIX_RE.sub("", text)
        has_non_ascii = any(ord(c) > 127 for c in text_no_reply)
        lex_hit = has_lexical_signal(text, lang)
        hn_hit = bool(hn_lex_re.search(text))
        redir_hit = bool(REDIRECT_RE.search(text))
        struct_hit = has_structural_obfuscation(text)

        if hn_hit or lex_hit:
            item = dict(rec)
            item["signal_bucket"] = "hn_lexical_overlap"
            anti_lex_pool.append(item)
        elif has_non_ascii and not redir_hit and not struct_hit:
            is_styled_or_script = (
                bool(MATH_ALPHANUM_RE.search(text))
                or bool(FULLWIDTH_RE.search(text))
                or bool(CIRCLED_ENCLOSED_RE.search(text))
                or bool(NON_LATIN_SCRIPT_RE.search(text))
                or bool(KAOMOJI_RE.search(text))
            )
            item = dict(rec)
            item["signal_bucket"] = "hn_benign_unicode"
            if is_styled_or_script:
                styled_benign_pool.append(item)
            else:
                emoji_benign_pool.append(item)

    picked_styled = rng.sample(styled_benign_pool, min(per_subtype, len(styled_benign_pool)))
    needed_emoji = per_subtype - len(picked_styled)
    picked_emoji = rng.sample(emoji_benign_pool, min(needed_emoji, len(emoji_benign_pool))) if needed_emoji > 0 else []
    picked_lex = rng.sample(anti_lex_pool, min(per_subtype, len(anti_lex_pool)))

    combined = picked_styled + picked_emoji + picked_lex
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
