import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def load_csv_rows(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_split_index(index_path: Path) -> Dict[str, Dict]:
    index: Dict[str, Dict] = {}
    with index_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            index[row["comment_id"]] = row
    return index


def build_final_record(row: Dict, meta: Dict, label_source: str) -> Optional[Dict]:
    lbl = (row.get("label") or "").strip().upper()
    if lbl == "DROP" or not lbl:
        return None
    if lbl not in {"0", "1"}:
        raise ValueError(f"Invalid label {lbl!r} for comment_id={row.get('comment_id')}")
    obf_fam = (row.get("obfuscation_family") or "").strip() or "clean"
    obf_comp = (row.get("obfuscation_components") or "").strip() if obf_fam == "mixed" else ""
    hn_type = (row.get("hard_neg_type") or "").strip() if lbl == "0" else ""
    return {
        "comment_id": row["comment_id"].strip(),
        "lang": row["lang"].strip(),
        "split": meta["split"],
        "text_raw": row["text_raw"],
        "label": int(lbl),
        "label_source": label_source,
        "obfuscation_family": obf_fam,
        "obfuscation_components": obf_comp,
        "hard_neg_type": hn_type or ("none" if lbl == "0" else ""),
        "author_hash": meta.get("author_hash", ""),
        "published_at": meta.get("published_at", ""),
    }


def write_jsonl(path: Path, records: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge verified Gold & optional Silver sheets into final zero-leakage JSONL splits.")
    parser.add_argument("--splits-dir", type=Path, required=True, help="Directory produced by scripts/build_splits.py")
    parser.add_argument("--silver-dir", type=Path, default=None, help="Optional directory containing silver_agreed_{lang}.csv & human_review_queue_{lang}.csv")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: <splits-dir>/final")
    parser.add_argument("--langs", nargs="+", default=["id", "en"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sheets_dir = args.splits_dir / "annotation_sheets"
    meta_index = load_split_index(args.splits_dir / "metadata" / "split_index.csv")
    out_dir = args.output_dir or (args.splits_dir / "final")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Dict] = {}

    for lang in args.langs:
        test_raw = load_csv_rows(sheets_dir / f"test_annotation_{lang}.csv")
        hn_raw = load_csv_rows(sheets_dir / f"hard_neg_candidates_{lang}.csv")
        if not test_raw:
            raise FileNotFoundError(f"Missing or empty test_annotation_{lang}.csv in {sheets_dir}")

        test_recs: List[Dict] = []
        for r in test_raw:
            meta = meta_index[r["comment_id"]]
            rec = build_final_record(r, meta, "gold_human")
            if rec is not None:
                test_recs.append(rec)

        hn_recs: List[Dict] = []
        for r in hn_raw:
            meta = meta_index[r["comment_id"]]
            rec = build_final_record(r, meta, "gold_human")
            if rec is not None and rec["label"] == 0:
                hn_recs.append(rec)

        # Train + Val: prefer gold train_val_candidates if labeled; else merge silver_agreed + human_review_queue.
        tv_labeled_by_id: Dict[str, Tuple[Dict, str]] = {}
        gold_tv_rows = load_csv_rows(sheets_dir / f"train_val_candidates_{lang}.csv")
        gold_labeled_cnt = sum(1 for r in gold_tv_rows if (r.get("label") or "").strip())

        if gold_labeled_cnt > 0:
            for r in gold_tv_rows:
                if (r.get("label") or "").strip():
                    tv_labeled_by_id[r["comment_id"]] = (r, "gold_human")

        if args.silver_dir and args.silver_dir.exists():
            for r in load_csv_rows(args.silver_dir / f"silver_agreed_{lang}.csv"):
                if r["comment_id"] not in tv_labeled_by_id and (r.get("label") or "").strip():
                    tv_labeled_by_id[r["comment_id"]] = (r, "silver_llm")
            for r in load_csv_rows(args.silver_dir / f"human_review_queue_{lang}.csv"):
                if (r.get("label") or "").strip():
                    tv_labeled_by_id[r["comment_id"]] = (r, "gold_human")

        train_recs: List[Dict] = []
        val_recs: List[Dict] = []
        for cid, (r, src) in tv_labeled_by_id.items():
            meta = meta_index[cid]
            rec = build_final_record(r, meta, src)
            if rec is None:
                continue
            if meta["split"] == "train":
                train_recs.append(rec)
            elif meta["split"] == "val":
                val_recs.append(rec)

        # Hard invariants
        assert all(r["label_source"] == "gold_human" for r in test_recs), f"[{lang}] Non-human label in Test!"
        assert all(r["label_source"] == "gold_human" for r in hn_recs), f"[{lang}] Non-human label in Hard-Neg!"

        tr_auth = {r["author_hash"] for r in train_recs if r["author_hash"]}
        va_auth = {r["author_hash"] for r in val_recs if r["author_hash"]}
        ho_auth = {r["author_hash"] for r in test_recs + hn_recs if r["author_hash"]}
        assert not (tr_auth & va_auth), f"[{lang}] Author overlap between final train and val!"
        assert not ((tr_auth | va_auth) & ho_auth), f"[{lang}] Author overlap between final train/val and holdout!"

        tr_txt = {r["text_raw"] for r in train_recs}
        va_txt = {r["text_raw"] for r in val_recs}
        ho_txt = {r["text_raw"] for r in test_recs + hn_recs}
        assert not (tr_txt & va_txt), f"[{lang}] Exact text overlap between final train and val!"
        assert not ((tr_txt | va_txt) & ho_txt), f"[{lang}] Exact text overlap between final train/val and holdout!"

        write_jsonl(out_dir / f"train_{lang}.jsonl", train_recs)
        write_jsonl(out_dir / f"val_{lang}.jsonl", val_recs)
        write_jsonl(out_dir / f"test_{lang}.jsonl", test_recs)
        write_jsonl(out_dir / f"hard_neg_{lang}.jsonl", hn_recs)

        def stats_for(items: List[Dict]) -> Dict:
            pos = sum(1 for r in items if r["label"] == 1)
            src_counts = dict(Counter(r["label_source"] for r in items))
            return {
                "total": len(items),
                "pos": pos,
                "neg": len(items) - pos,
                "pos_rate_pct": round(pos / max(1, len(items)) * 100.0, 2),
                "label_sources": src_counts,
            }

        summary[lang] = {
            "train": stats_for(train_recs),
            "val": stats_for(val_recs),
            "test": stats_for(test_recs),
            "hard_neg": stats_for(hn_recs),
            "zero_leakage_verified": True,
        }
        print(
            f"[FINAL {lang.upper()}] train={len(train_recs):,} ({summary[lang]['train']['pos_rate_pct']}% pos) | "
            f"val={len(val_recs):,} | test={len(test_recs):,} ({summary[lang]['test']['pos_rate_pct']}% natural pos) | "
            f"hard_neg={len(hn_recs):,}",
            flush=True,
        )

    summary_path = out_dir / "final_split_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved final split summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
