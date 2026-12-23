import csv
import os
import random
from pathlib import Path
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

load_dotenv()
API_KEY = os.getenv("YOUTUBE_API_KEY")
if not API_KEY:
    raise RuntimeError("YOUTUBE_API_KEY is not set in .env")

CATEGORIES = {
    "20": "gaming",
    "25": "berita",
    "24": "podcast_hiburan",
    "17": "olahraga",
    "27": "edukasi",
    "22": "vlog_opini",
}

VIDEOS_PER_CATEGORY = 13
SEED = 42
OUTPUT_CSV = Path("videos.csv")


def main() -> None:
    random.seed(SEED)
    youtube = build("youtube", "v3", developerKey=API_KEY)
    selected_rows = []
    seen_ids = set()

    for cat_id, cat_name in CATEGORIES.items():
        try:
            resp = youtube.videos().list(
                part="snippet,statistics",
                chart="mostPopular",
                regionCode="ID",
                videoCategoryId=cat_id,
                maxResults=50,
            ).execute()

            candidates = [
                item["id"]
                for item in resp.get("items", [])
                if item["id"] not in seen_ids
                and int(item.get("statistics", {}).get("commentCount", 0)) >= 200
            ]

            picked = random.sample(candidates, min(VIDEOS_PER_CATEGORY, len(candidates)))
            for vid in picked:
                seen_ids.add(vid)
                selected_rows.append({"video_id": vid, "category": cat_name})

            print(f"[OK] {cat_name} (ID {cat_id}): {len(picked)}/{len(candidates)} videos")
        except HttpError as err:
            print(f"[SKIP] {cat_name} (ID {cat_id}): HTTP {err.resp.status}")

    random.shuffle(selected_rows)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["video_id", "category"])
        writer.writeheader()
        writer.writerows(selected_rows)

    print(f"Saved {len(selected_rows)} stratified videos to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
