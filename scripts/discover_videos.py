import argparse
import csv
import os
import random
from pathlib import Path
from typing import Dict, List, Set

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
    },
}

FIELDNAMES = ["video_id", "region", "lang", "category", "wave", "comment_count"]


def load_existing(path: Path) -> tuple[List[Dict], Set[str]]:
    if not path.exists():
        return [], set()
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows, {r["video_id"].strip() for r in rows if r.get("video_id")}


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
) -> List[tuple[str, int]]:
    """Optional Wave 2+ expansion via topic search (costs 100 quota units/call)."""
    search_resp = youtube.search().list(
        part="id",
        type="video",
        regionCode=region,
        q=query,
        order="relevance",
        maxResults=max_results,
    ).execute()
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
    parser = argparse.ArgumentParser(description="Multi-wave bilingual YouTube video discovery.")
    parser.add_argument("--region", choices=["ID", "US", "ALL"], default="ALL")
    parser.add_argument("--wave", type=int, default=1)
    parser.add_argument("--per-category", type=int, default=25)
    parser.add_argument("--min-comments", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("videos.csv"))
    parser.add_argument(
        "--search-queries",
        nargs="*",
        default=[],
        help="Optional topic queries for Wave 2+ expansion (100 quota units/query; requires single --region).",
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

    regions = ["ID", "US"] if args.region == "ALL" else [args.region]
    for region in regions:
        cfg = REGION_CONFIG[region]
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
                        "wave": str(args.wave),
                        "comment_count": str(count),
                    })
                print(f"[OK] {region}/{cat_name} (cat {cat_id}): +{len(picked)}/{len(candidates)} videos")
            except HttpError as err:
                print(f"[SKIP] {region}/{cat_name} (cat {cat_id}): HTTP {err.resp.status}")

        for query in args.search_queries:
            try:
                candidates = fetch_search_videos(youtube, region, query, args.min_comments, seen_ids)
                for vid, count in candidates:
                    seen_ids.add(vid)
                    new_rows.append({
                        "video_id": vid,
                        "region": region,
                        "lang": cfg["lang"],
                        "category": f"topic_{query.lower().replace(' ', '_')[:24]}",
                        "wave": str(args.wave),
                        "comment_count": str(count),
                    })
                print(f"[OK] {region}/search '{query}': +{len(candidates)} videos")
            except HttpError as err:
                print(f"[SKIP] {region}/search '{query}': HTTP {err.resp.status}")

    random.shuffle(new_rows)
    all_rows = existing_rows + new_rows
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Wave {args.wave} complete: +{len(new_rows)} new videos (total {len(all_rows)} in {args.output})")


if __name__ == "__main__":
    main()
