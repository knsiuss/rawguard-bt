import argparse
import csv
import json
import os
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

load_dotenv()

REGION_CONFIG: Dict[str, Dict] = {
    "ID": {
        "lang": "id",
        "categories": {
            "20": "gaming",
            "25": "berita",
            "24": "podcast_hiburan",
            "17": "olahraga",
            "27": "edukasi",
            "22": "vlog_opini",
        },
        "ecosystem_queries": [
            "podcast indonesia",
            "mobile legends",
            "free fire indonesia",
            "highlight sepak bola",
            "timnas indonesia",
            "dangdut koplo terbaru",
            "komedi indonesia",
            "review gadget indonesia",
        ],
    },
    "US": {
        "lang": "en",
        "categories": {
            "28": "science_tech",
            "25": "news_politics",
            "24": "entertainment_podcast",
            "20": "gaming",
            "27": "education",
            "22": "people_blogs",
        },
        "ecosystem_queries": [
            "crypto news today",
            "bitcoin price analysis",
            "ethereum news",
            "personal finance podcast",
            "stock market today",
            "investing for beginners",
            "forex trading live",
            "solana crypto news",
        ],
    },
}

FIELDNAMES = ["video_id", "region", "lang", "category", "stratum", "wave", "comment_count"]


def load_existing(path: Path) -> tuple[List[Dict], Set[str]]:
    if not path.exists():
        return [], set()
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    normalized: List[Dict] = []
    for r in rows:
        if not r.get("video_id"):
            continue
        cat = (r.get("category") or "").strip()
        default_stratum = (
            "high_exposure_topic" if cat.startswith("topic_")
            else ("curated_seed" if cat == "manual" else "baseline_chart")
        )
        normalized.append({
            "video_id": r["video_id"].strip(),
            "region": (r.get("region") or "ID").strip(),
            "lang": (r.get("lang") or "id").strip(),
            "category": cat,
            "stratum": (r.get("stratum") or default_stratum).strip(),
            "wave": str(r.get("wave", "1")).strip(),
            "comment_count": str(r.get("comment_count", "0")).strip(),
        })
    return normalized, {r["video_id"] for r in normalized}


def fetch_category_videos(
    youtube,
    region: str,
    cat_id: str,
    min_comments: int,
    seen_ids: Set[str],
) -> List[tuple[str, int]]:
    resp = youtube.videos().list(
        part="snippet,statistics",
        chart="mostPopular",
        regionCode=region,
        videoCategoryId=cat_id,
        maxResults=50,
    ).execute()

    candidates: List[tuple[str, int]] = []
    for item in resp.get("items", []):
        vid = item["id"]
        if vid in seen_ids:
            continue
        comment_count = int(item.get("statistics", {}).get("commentCount", 0))
        if comment_count >= min_comments:
            candidates.append((vid, comment_count))
    return candidates


def fetch_search_videos(
    youtube,
    region: str,
    query: str,
    min_comments: int,
    seen_ids: Set[str],
    max_results: int = 25,
    order: str = "viewCount",
    published_after: Optional[str] = None,
) -> List[tuple[str, int]]:
    """High-exposure organic topic sampling (100 quota units/call; recency-controlled)."""
    kwargs = {
        "part": "id",
        "type": "video",
        "regionCode": region,
        "q": query,
        "order": order,
        "maxResults": max_results,
    }
    if published_after:
        kwargs["publishedAfter"] = published_after
    search_resp = youtube.search().list(**kwargs).execute()
    vids = [
        item["id"]["videoId"]
        for item in search_resp.get("items", [])
        if item.get("id", {}).get("videoId") and item["id"]["videoId"] not in seen_ids
    ]
    if not vids:
        return []

    stats_resp = youtube.videos().list(part="statistics", id=",".join(vids)).execute()
    candidates: List[tuple[str, int]] = []
    for item in stats_resp.get("items", []):
        count = int(item.get("statistics", {}).get("commentCount", 0))
        if count >= min_comments:
            candidates.append((item["id"], count))
    return candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-stage stratified bilingual YouTube video discovery.")
    parser.add_argument("--region", choices=["ID", "US", "ALL"], default="ALL")
    parser.add_argument("--wave", type=int, default=1)
    parser.add_argument("--per-category", type=int, default=20, help="Videos/category from mostPopular baseline chart (0 to skip).")
    parser.add_argument("--min-comments", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("videos.csv"))
    parser.add_argument("--log-dir", type=Path, default=None, help="Optional directory to save sampling_protocol_wave{W}.json.")
    parser.add_argument(
        "--published-within-days",
        type=int,
        default=30,
        help="Recency window in days for topic search (0 = no recency filter). Captures live spam before moderation purge.",
    )
    parser.add_argument(
        "--search-order",
        choices=["viewCount", "date", "relevance"],
        default="viewCount",
        help="YouTube search ranking order for high-exposure organic topics.",
    )
    parser.add_argument(
        "--use-ecosystem-queries",
        action="store_true",
        help="Include built-in high-exposure organic ecosystem queries for the selected region(s).",
    )
    parser.add_argument(
        "--search-queries",
        nargs="*",
        default=[],
        help="Optional custom topic queries (100 quota units/query; requires single --region).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        raise RuntimeError("YOUTUBE_API_KEY is not set in .env")
    if args.search_queries and args.region == "ALL":
        raise ValueError("--search-queries requires --region ID or --region US.")

    random.seed(args.seed + args.wave)
    youtube = build("youtube", "v3", developerKey=api_key)
    existing_rows, seen_ids = load_existing(args.output)
    new_rows: List[Dict] = []

    published_after: Optional[str] = None
    if args.published_within_days and args.published_within_days > 0:
        dt = datetime.now(timezone.utc) - timedelta(days=args.published_within_days)
        published_after = dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    regions = ["ID", "US"] if args.region == "ALL" else [args.region]
    for region in regions:
        cfg = REGION_CONFIG[region]
        if args.per_category > 0:
            for cat_id, cat_name in cfg["categories"].items():
                try:
                    candidates = fetch_category_videos(youtube, region, cat_id, args.min_comments, seen_ids)
                    picked = random.sample(candidates, min(args.per_category, len(candidates)))
                    for vid, count in picked:
                        seen_ids.add(vid)
                        new_rows.append({
                            "video_id": vid,
                            "region": region,
                            "lang": cfg["lang"],
                            "category": cat_name,
                            "stratum": "baseline_chart",
                            "wave": str(args.wave),
                            "comment_count": str(count),
                        })
                    print(f"[OK] {region}/{cat_name} (cat {cat_id}, baseline_chart): +{len(picked)}/{len(candidates)} videos", flush=True)
                except HttpError as err:
                    print(f"[SKIP] {region}/{cat_name} (cat {cat_id}): HTTP {err.resp.status}", flush=True)

        queries = list(args.search_queries)
        if args.use_ecosystem_queries:
            for q in cfg["ecosystem_queries"]:
                if q not in queries:
                    queries.append(q)

        for query in queries:
            try:
                candidates = fetch_search_videos(
                    youtube,
                    region,
                    query,
                    args.min_comments,
                    seen_ids,
                    order=args.search_order,
                    published_after=published_after,
                )
                for vid, count in candidates:
                    seen_ids.add(vid)
                    new_rows.append({
                        "video_id": vid,
                        "region": region,
                        "lang": cfg["lang"],
                        "category": f"topic_{query.lower().replace(' ', '_')[:24]}",
                        "stratum": "high_exposure_topic",
                        "wave": str(args.wave),
                        "comment_count": str(count),
                    })
                print(
                    f"[OK] {region}/search '{query}' (high_exposure_topic, days={args.published_within_days}, order={args.search_order}): +{len(candidates)} videos",
                    flush=True,
                )
            except HttpError as err:
                print(f"[SKIP] {region}/search '{query}': HTTP {err.resp.status}", flush=True)

    random.shuffle(new_rows)
    all_rows = existing_rows + new_rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_rows)

    if args.log_dir:
        args.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = args.log_dir / f"sampling_protocol_wave{args.wave}.json"
        log_payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "wave": args.wave,
            "regions": regions,
            "seed": args.seed,
            "per_category": args.per_category,
            "min_comments": args.min_comments,
            "published_within_days": args.published_within_days,
            "published_after_utc": published_after,
            "search_order": args.search_order,
            "use_ecosystem_queries": args.use_ecosystem_queries,
            "custom_search_queries": args.search_queries,
            "added_videos": len(new_rows),
            "total_videos": len(all_rows),
        }
        log_path.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wave {args.wave} complete: +{len(new_rows)} new videos (total {len(all_rows)} in {args.output})", flush=True)


if __name__ == "__main__":
    main()
