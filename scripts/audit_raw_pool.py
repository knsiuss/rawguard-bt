import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from datasketch import MinHash, MinHashLSH

YT_REPLY_ZW_PREFIX_RE = re.compile(r"^\u200b@\S+\s*")
INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]")
INVISIBLE_CHECK_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff\u00ad]")
MATH_ALPHANUM_RE = re.compile(r"[\U0001d400-\U0001d7ff]")
FULLWIDTH_RE = re.compile(r"[\uff01-\uff5e]")
CIRCLED_ENCLOSED_RE = re.compile(r"[\u2460-\u24ff\U0001f100-\U0001f1ff]")
COMBINING_MARKS_RE = re.compile(r"[\u0300-\u036f\u20dd-\u20e4]")
CYRILLIC_GREEK_RE = re.compile(r"[\u0400-\u04ff\u0370-\u03ff]")
SPACED_RE = re.compile(r"(?:\b[A-Za-z0-9]{1,3}\s+){3,}[A-Za-z0-9]{1,3}\b")
DOTTED_RE = re.compile(r"\b(?:[A-Za-z0-9][.\-_/*]){3,}[A-Za-z0-9]\b")
BRAND_DIGITS_RE = re.compile(
    r"\b[A-Za-z]{3,12}(?:77|88|99|123|128|138|168|188|303|365|777|888|4d)\b",
    re.IGNORECASE,
)

LEXICAL_PATTERNS = {
    "id": re.compile(
        r"\b(sl[o0]t|g[a4]c[o0]r|m[a4]xw[i1]n|jud[o0]l|t[o0]g[e3]l|sc[a4]tt[e3]r|z[e3]us|p[o0]l[a4]\s*rtp|wd\s*l[a4]nc[a4]r|jp\s*p[a4]us|b[o0]n[u]s\s*n[e3]w\s*m[e3]mb[e3]r|rungkad|boncos|jepe|mahjong\s*ways|link\s*alternatif)\b",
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


def detect_obfuscation_signals(text: str) -> Dict[str, bool]:
    text_no_reply = YT_REPLY_ZW_PREFIX_RE.sub("", text)
    has_latin = bool(re.search(r"[A-Za-z]", text))
    math_hit = bool(MATH_ALPHANUM_RE.search(text))
    fullwidth_hit = bool(FULLWIDTH_RE.search(text))
    circled_hit = bool(CIRCLED_ENCLOSED_RE.search(text))
    combining_hit = bool(COMBINING_MARKS_RE.search(text))
    homoglyph_hit = has_latin and bool(CYRILLIC_GREEK_RE.search(text))
    real_invis_hit = bool(INVISIBLE_CHECK_RE.search(text_no_reply))
    spaced_hit = bool(SPACED_RE.search(text))
    dotted_hit = bool(DOTTED_RE.search(text))
    any_real_unicode = math_hit or fullwidth_hit or circled_hit or combining_hit or homoglyph_hit or real_invis_hit
    yt_reply_zw_only = (not any_real_unicode) and bool(INVISIBLE_RE.search(text))
    return {
        "math_alnum": math_hit,
        "fullwidth": fullwidth_hit,
        "circled_enclosed": circled_hit,
        "combining_marks": combining_hit,
        "homoglyph_cyr_grk": homoglyph_hit,
        "real_invisible": real_invis_hit,
        "spaced_letters": spaced_hit,
        "dotted_punct": dotted_hit,
        "any_unicode": any_real_unicode,
        "any_structural": spaced_hit or dotted_hit,
        "yt_reply_zw_only": yt_reply_zw_only,
    }


def has_unicode_obfuscation_signal(text: str) -> bool:
    return detect_obfuscation_signals(text)["any_unicode"]


def build_minhash(text: str, num_perm: int = 64) -> MinHash:
    m = MinHash(num_perm=num_perm)
    compact = re.sub(r"\s+", " ", text.lower()).strip()
    shingles = [compact[i : i + 4] for i in range(max(1, len(compact) - 3))]
    for sh in shingles:
        m.update(sh.encode("utf-8"))
    return m


def percentile_summary(values: List[int]) -> Dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.int64)
    return {
        "count": int(arr.size),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(arr.max()),
        "pct_le_512": round(float((arr <= 512).mean() * 100.0), 2),
        "pct_le_1024": round(float((arr <= 1024).mean() * 100.0), 2),
    }


def audit_language(records: List[Dict], lang: str, lsh_threshold: float, args: argparse.Namespace) -> Dict:
    raw_total = len(records)
    empty_dropped = 0
    exact_dups = 0
    near_dups = 0
    seen_texts = set()
    lsh = MinHashLSH(threshold=lsh_threshold, num_perm=64)
    unique_records: List[Dict] = []

    for idx, rec in enumerate(records):
        text = rec.get("text_raw", "")
        if is_empty_or_invisible(text):
            empty_dropped += 1
        elif text in seen_texts:
            exact_dups += 1
        else:
            seen_texts.add(text)
            mh = build_minhash(text)
            if lsh.query(mh):
                near_dups += 1
            else:
                lsh.insert(f"{lang}_{idx}", mh)
                unique_records.append(rec)

        if (idx + 1) % 10000 == 0 or (idx + 1) == raw_total:
            print(
                f"[AUDIT {lang.upper()}] {idx + 1:,}/{raw_total:,} processed "
                f"| unique={len(unique_records):,} | exact_dup={exact_dups:,} | near_dup={near_dups:,}",
                flush=True,
            )

    lex_re = LEXICAL_PATTERNS.get(lang, LEXICAL_PATTERNS["en"])
    video_counts = Counter(r["video_id"] for r in unique_records)
    cat_total = Counter()
    cat_spam = Counter()

    byte_lens_all: List[int] = []
    byte_lens_non_ascii: List[int] = []
    spam_candidates = 0
    benign_unicode_candidates = 0
    unicode_anomaly_hits = 0
    family_counts = Counter()

    for rec in unique_records:
        text = rec["text_raw"]
        blen = rec.get("byte_len", len(text.encode("utf-8")))
        byte_lens_all.append(blen)
        text_no_reply = YT_REPLY_ZW_PREFIX_RE.sub("", text)
        has_non_ascii = any(ord(c) > 127 for c in text_no_reply)
        if has_non_ascii:
            byte_lens_non_ascii.append(blen)

        lex_hit = bool(lex_re.search(text)) or (lang == "id" and bool(BRAND_DIGITS_RE.search(text)))
        redir_hit = bool(REDIRECT_RE.search(text))
        sig = detect_obfuscation_signals(text)
        uni_hit = sig["any_unicode"]
        struct_hit = sig["any_structural"]

        for k in (
            "math_alnum", "fullwidth", "circled_enclosed", "combining_marks",
            "homoglyph_cyr_grk", "real_invisible", "spaced_letters", "dotted_punct",
            "yt_reply_zw_only",
        ):
            if sig[k]:
                family_counts[k] += 1
        if lex_hit:
            family_counts["lexical_core_or_brand"] += 1
        if redir_hit:
            family_counts["redirect_cta"] += 1
        if uni_hit:
            unicode_anomaly_hits += 1

        cat = rec.get("category", "unknown")
        cat_total[cat] += 1
        if lex_hit or redir_hit or uni_hit or struct_hit:
            spam_candidates += 1
            cat_spam[cat] += 1
        elif has_non_ascii:
            benign_unicode_candidates += 1

    vc_vals = list(video_counts.values())
    video_stats = {}
    if vc_vals:
        q25, q50, q75 = np.percentile(vc_vals, [25, 50, 75])
        video_stats = {
            "unique_videos": len(vc_vals),
            "median": float(q50),
            "iqr": float(q75 - q25),
            "min": int(min(vc_vals)),
            "max": int(max(vc_vals)),
        }

    unique_clean = len(unique_records)
    criteria = {
        "unique_clean_ge_target": unique_clean >= args.min_unique,
        "spam_candidates_ge_target": spam_candidates >= args.min_spam_candidates,
        "benign_unicode_ge_target": benign_unicode_candidates >= args.min_benign_unicode,
    }
    category_yield = {
        cat: {
            "unique_comments": cat_total[cat],
            "spam_candidates": cat_spam[cat],
            "est_candidate_rate_pct": round(cat_spam[cat] / max(1, cat_total[cat]) * 100.0, 2),
        }
        for cat in sorted(cat_total.keys())
    }

    return {
        "raw_total": raw_total,
        "empty_dropped": empty_dropped,
        "exact_dups": exact_dups,
        "minhash_near_dups": near_dups,
        "unique_clean": unique_clean,
        "retention_pct": round(unique_clean / max(1, raw_total) * 100.0, 2),
        "estimated_unique_spam_candidates": spam_candidates,
        "estimated_unicode_anomaly_hits": unicode_anomaly_hits,
        "estimated_benign_unicode_candidates": benign_unicode_candidates,
        "obfuscation_family_counts": dict(family_counts),
        "video_distribution": video_stats,
        "byte_length_all": percentile_summary(byte_lens_all),
        "byte_length_non_ascii": percentile_summary(byte_lens_non_ascii),
        "category_yield": category_yield,
        "stopping_criteria": criteria,
        "verdict": "PASS" if all(criteria.values()) else "NEEDS_NEXT_WAVE",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit raw YouTube pool, MinHash shrinkage, byte percentiles & stopping criteria.")
    parser.add_argument("--input", type=Path, default=Path("data/raw_comments_utf8.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("logs/raw_pool_audit.json"))
    parser.add_argument("--lsh-threshold", type=float, default=0.85)
    parser.add_argument("--min-unique", type=int, default=80000)
    parser.add_argument("--min-spam-candidates", type=int, default=4000)
    parser.add_argument("--min-benign-unicode", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Raw pool not found: {args.input}")

    print(f"[LOAD] Reading {args.input}...", flush=True)
    by_lang: Dict[str, List[Dict]] = defaultdict(list)
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            by_lang[rec.get("lang", "unknown")].append(rec)

    loaded_summary = ", ".join(f"{k}={len(v):,}" for k, v in sorted(by_lang.items()))
    print(f"[LOAD] Loaded {sum(len(v) for v in by_lang.values()):,} records: {loaded_summary}", flush=True)

    report = {lang: audit_language(recs, lang, args.lsh_threshold, args) for lang, recs in sorted(by_lang.items())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for lang, stats in report.items():
        b_all = stats["byte_length_all"]
        print(
            f"[{lang.upper()}] raw={stats['raw_total']:,} -> unique={stats['unique_clean']:,} "
            f"({stats['retention_pct']}%) | spam_cand={stats['estimated_unique_spam_candidates']:,} "
            f"| benign_uni={stats['estimated_benign_unicode_candidates']:,} "
            f"| p99={b_all.get('p99', 0):.0f}B (<=1024B: {b_all.get('pct_le_1024', 0)}%) "
            f"| verdict={stats['verdict']}",
            flush=True,
        )
    print(f"Saved full audit report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
