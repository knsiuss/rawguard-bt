import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from sklearn.metrics import cohen_kappa_score

VALID_LABELS = {"0", "1", "DROP"}
VALID_OBF_FAMILIES = {"", "clean", "homoglyph", "zero_width", "leetspeak", "spacing_symbol", "mixed"}
VALID_HN_TYPES = {"", "none", "benign_unicode", "anti_judol", "anti_scam"}


def load_annotations(path: Path, lang_filter: Optional[str] = None) -> Tuple[Dict[str, Dict], List[str]]:
    rows_by_id: Dict[str, Dict] = {}
    warnings: List[str] = []

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_num, row in enumerate(reader, start=2):
            cid = (row.get("comment_id") or "").strip()
            lang = (row.get("lang") or "").strip()
            if not cid:
                continue
            if lang_filter and lang != lang_filter:
                continue

            label = (row.get("label") or "").strip().upper()
            obf_fam = (row.get("obfuscation_family") or "").strip()
            obf_comp = (row.get("obfuscation_components") or "").strip()
            hn_type = (row.get("hard_neg_type") or "").strip()

            if label and label not in VALID_LABELS:
                warnings.append(f"{path.name}:{row_num} ({cid}) invalid label={label!r}")
            if obf_fam not in VALID_OBF_FAMILIES:
                warnings.append(f"{path.name}:{row_num} ({cid}) invalid obfuscation_family={obf_fam!r}")
            if obf_fam == "mixed" and not obf_comp:
                warnings.append(f"{path.name}:{row_num} ({cid}) missing obfuscation_components for 'mixed'")
            if hn_type not in VALID_HN_TYPES:
                warnings.append(f"{path.name}:{row_num} ({cid}) invalid hard_neg_type={hn_type!r}")
            if label == "1" and hn_type not in {"", "none"}:
                warnings.append(f"{path.name}:{row_num} ({cid}) hard_neg_type={hn_type!r} set on label=1")

            rows_by_id[cid] = {
                "comment_id": cid,
                "lang": lang or "unknown",
                "text_raw": row.get("text_raw") or "",
                "label": label,
                "obfuscation_family": obf_fam,
                "obfuscation_components": obf_comp,
                "hard_neg_type": hn_type,
                "notes": (row.get("notes") or "").strip(),
            }

    return rows_by_id, warnings


def safe_kappa(y_a: List[str], y_b: List[str]) -> Optional[float]:
    if not y_a:
        return None
    if y_a == y_b and len(set(y_a)) == 1:
        return 1.0
    score = float(cohen_kappa_score(y_a, y_b))
    if math.isnan(score):
        return 1.0 if y_a == y_b else 0.0
    return round(score, 4)


def bootstrap_kappa_ci(
    y_a: List[str],
    y_b: List[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> Optional[List[float]]:
    n = len(y_a)
    if n < 2:
        return None
    rng = random.Random(seed)
    scores: List[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        ba = [y_a[i] for i in idxs]
        bb = [y_b[i] for i in idxs]
        k = safe_kappa(ba, bb)
        if k is not None:
            scores.append(k)
    if not scores:
        return None
    scores.sort()
    lo = scores[max(0, int(0.025 * len(scores)))]
    hi = scores[min(len(scores) - 1, int(0.975 * len(scores)))]
    return [round(lo, 4), round(hi, 4)]


def load_many_annotations(paths: Sequence[Path], lang_filter: Optional[str] = None) -> Tuple[Dict[str, Dict], List[str]]:
    merged: Dict[str, Dict] = {}
    all_warnings: List[str] = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Annotation file not found: {p}")
        rows, warns = load_annotations(p, lang_filter)
        merged.update(rows)
        all_warnings.extend(warns)
    return merged, all_warnings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate 2: Compute Cohen's kappa (with 95% bootstrap CI) and export adjudication sheets.")
    parser.add_argument("--annotator-a", type=Path, nargs="+", required=True, help="One or more primary annotator CSVs (e.g. test + hard_neg).")
    parser.add_argument("--annotator-b", type=Path, nargs="+", required=True, help="One or more blind second-annotator CSVs.")
    parser.add_argument("--output-dir", type=Path, default=Path("logs/kappa"))
    parser.add_argument("--min-kappa", type=float, default=0.80)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lang", type=str, default=None, help="Optional filter for a single language (id or en).")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any language fails min-kappa.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows_a, warn_a = load_many_annotations(args.annotator_a, args.lang)
    rows_b, warn_b = load_many_annotations(args.annotator_b, args.lang)

    overlap_ids = sorted(set(rows_a.keys()) & set(rows_b.keys()))
    if not overlap_ids:
        raise ValueError("No overlapping comment_id rows found between annotator A and annotator B.")

    by_lang: Dict[str, List[Tuple[Dict, Dict]]] = defaultdict(list)
    for cid in overlap_ids:
        ra, rb = rows_a[cid], rows_b[cid]
        if not ra["label"] or not rb["label"]:
            continue
        by_lang[ra["lang"]].append((ra, rb))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_langs: Dict[str, Dict] = {}

    for lang, pairs in sorted(by_lang.items()):
        all_a = [ra["label"] for ra, _ in pairs]
        all_b = [rb["label"] for _, rb in pairs]
        bin_pairs = [(ra, rb) for ra, rb in pairs if ra["label"] in {"0", "1"} and rb["label"] in {"0", "1"}]
        bin_a = [ra["label"] for ra, _ in bin_pairs]
        bin_b = [rb["label"] for _, rb in bin_pairs]

        kappa_bin = safe_kappa(bin_a, bin_b)
        kappa_ci95 = bootstrap_kappa_ci(bin_a, bin_b, n_boot=args.n_boot, seed=args.seed)
        kappa_all = safe_kappa(all_a, all_b) if ("DROP" in all_a or "DROP" in all_b) else kappa_bin

        agree_bin = sum(1 for a, b in zip(bin_a, bin_b) if a == b)
        raw_agree_pct = round(agree_bin / max(1, len(bin_a)) * 100.0, 2)

        cm = Counter(f"{a}_{b}" for a, b in zip(bin_a, bin_b))
        disagreements = [
            {
                "comment_id": ra["comment_id"],
                "lang": lang,
                "text_raw": ra["text_raw"],
                "label_a": ra["label"],
                "label_b": rb["label"],
                "obfuscation_family_a": ra["obfuscation_family"],
                "obfuscation_family_b": rb["obfuscation_family"],
                "hard_neg_type_a": ra["hard_neg_type"],
                "hard_neg_type_b": rb["hard_neg_type"],
                "notes_a": ra["notes"],
                "notes_b": rb["notes"],
                "adjudicated_label": "",
            }
            for ra, rb in pairs
            if ra["label"] != rb["label"]
        ]

        dis_path = args.output_dir / f"disagreements_{lang}.csv"
        with dis_path.open("w", encoding="utf-8", newline="") as f:
            cols = [
                "comment_id", "lang", "text_raw", "label_a", "label_b",
                "obfuscation_family_a", "obfuscation_family_b",
                "hard_neg_type_a", "hard_neg_type_b", "notes_a", "notes_b", "adjudicated_label",
            ]
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(disagreements)

        passed = kappa_bin is not None and kappa_bin >= args.min_kappa
        report_langs[lang] = {
            "total_annotated_overlap": len(pairs),
            "binary_overlap": len(bin_pairs),
            "raw_agreement_pct": raw_agree_pct,
            "cohens_kappa_binary": kappa_bin,
            "cohens_kappa_ci95": kappa_ci95,
            "cohens_kappa_with_drop": kappa_all,
            "confusion_matrix_ab": dict(cm),
            "disagreements_count": len(disagreements),
            "disagreements_csv": str(dis_path),
            "pass_gate2": passed,
        }
        print(
            f"[KAPPA {lang.upper()}] n={len(bin_pairs)} | agree={raw_agree_pct}% "
            f"| kappa={kappa_bin} (95% CI: {kappa_ci95}) | disagreements={len(disagreements)} | pass={passed}",
            flush=True,
        )

    all_pass = bool(report_langs) and all(v["pass_gate2"] for v in report_langs.values())
    report = {
        "annotator_a": [str(p) for p in args.annotator_a],
        "annotator_b": [str(p) for p in args.annotator_b],
        "min_kappa": args.min_kappa,
        "overall_pass_gate2": all_pass,
        "rubric_warnings_a": warn_a[:50],
        "rubric_warnings_b": warn_b[:50],
        "rubric_warnings_count": {"a": len(warn_a), "b": len(warn_b)},
        "languages": report_langs,
    }
    report_path = args.output_dir / "kappa_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved kappa report to {report_path}", flush=True)

    if args.strict and not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
