import csv
import hashlib
import hmac
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

load_dotenv()

API_KEY = os.getenv("YOUTUBE_API_KEY")
HASH_SECRET = os.getenv("AUTHOR_HASH_SECRET")
if not API_KEY or not HASH_SECRET:
    raise RuntimeError("YOUTUBE_API_KEY and AUTHOR_HASH_SECRET must be set in .env")

VIDEOS_CSV = Path("videos.csv")
OUTPUT_JSONL = Path("data/raw_comments_utf8.jsonl")
STATE_FILE = Path("data/checkpoint_state.json")

MAX_QUOTA_PER_RUN = 9000
MAX_PAGES_PER_VIDEO = 7
FETCH_FULL_REPLIES = True
SLEEP_BETWEEN_CALLS = 0.15

INVISIBLE_CODEPOINTS = {
    "\u200b", "\u200c", "\u200d", "\u200e", "\u200f",
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
    "\u2060", "\u2066", "\u2067", "\u2068", "\u2069", "\ufeff",
}


def hash_author_id(raw_channel_id: Optional[str]) -> Optional[str]:
    if not raw_channel_id:
        return None
    return hmac.new(
        HASH_SECRET.encode("utf-8"),
        raw_channel_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:16]


def extract_record(
    comment_id: str,
    snippet: Dict,
    video_id: str,
    category: str,
    is_reply: bool,
    parent_id: Optional[str],
    collected_at: str,
) -> Dict:
    raw_text = snippet.get("textOriginal") or snippet.get("textDisplay") or ""
    author_channel_obj = snippet.get("authorChannelId") or {}
    return {
        "comment_id": comment_id,
        "video_id": video_id,
        "category": category,
        "is_reply": is_reply,
        "parent_id": parent_id,
        "author_hash": hash_author_id(author_channel_obj.get("value")),
        "text_raw": raw_text,
        "like_count": snippet.get("likeCount", 0),
        "published_at": snippet.get("publishedAt"),
        "updated_at": snippet.get("updatedAt"),
        "collected_at_utc": collected_at,
        "has_non_ascii": any(ord(ch) > 127 for ch in raw_text),
        "has_invisible_char": any(ch in INVISIBLE_CODEPOINTS for ch in raw_text),
    }


def load_state() -> Dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"completed_videos": [], "page_tokens": {}, "seen_comment_ids": []}


def save_state(state: Dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def fetch_all_replies(
    youtube,
    parent_id: str,
    video_id: str,
    category: str,
    collected_at: str,
    seen_ids: set,
    quota_counter: List[int],
) -> List[Dict]:
    records = []
    next_token = None
    while quota_counter[0] < MAX_QUOTA_PER_RUN:
        resp = youtube.comments().list(
            part="snippet",
            parentId=parent_id,
            maxResults=100,
            textFormat="plainText",
            pageToken=next_token,
        ).execute()
        quota_counter[0] += 1
        time.sleep(SLEEP_BETWEEN_CALLS)

        for item in resp.get("items", []):
            cid = item["id"]
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            records.append(
                extract_record(cid, item["snippet"], video_id, category, True, parent_id, collected_at)
            )

        next_token = resp.get("nextPageToken")
        if not next_token:
            break
    return records


def main() -> None:
    OUTPUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    youtube = build("youtube", "v3", developerKey=API_KEY)

    state = load_state()
    completed_videos = set(state["completed_videos"])
    seen_ids = set(state["seen_comment_ids"])
    quota_counter = [0]
    total_saved = 0

    with VIDEOS_CSV.open("r", encoding="utf-8") as f:
        video_rows = list(csv.DictReader(f))

    with OUTPUT_JSONL.open("a", encoding="utf-8") as out_f:
        for row in video_rows:
            video_id = row["video_id"].strip()
            category = row["category"].strip()

            if video_id in completed_videos:
                continue
            if quota_counter[0] >= MAX_QUOTA_PER_RUN:
                print(f"[STOP] Quota cap ({MAX_QUOTA_PER_RUN}) reached.")
                break

            next_page_token = state["page_tokens"].get(video_id)
            pages_fetched = 0

            try:
                while pages_fetched < MAX_PAGES_PER_VIDEO and quota_counter[0] < MAX_QUOTA_PER_RUN:
                    resp = youtube.commentThreads().list(
                        part="snippet,replies",
                        videoId=video_id,
                        maxResults=100,
                        order="time",
                        textFormat="plainText",
                        pageToken=next_page_token,
                    ).execute()
                    quota_counter[0] += 1
                    pages_fetched += 1
                    collected_at = datetime.now(timezone.utc).isoformat()
                    time.sleep(SLEEP_BETWEEN_CALLS)

                    batch = []
                    for item in resp.get("items", []):
                        top = item["snippet"]["topLevelComment"]
                        top_id = top["id"]
                        if top_id not in seen_ids:
                            seen_ids.add(top_id)
                            batch.append(
                                extract_record(top_id, top["snippet"], video_id, category, False, None, collected_at)
                            )

                        total_replies = item["snippet"].get("totalReplyCount", 0)
                        if total_replies > 0:
                            if FETCH_FULL_REPLIES and total_replies > 5:
                                batch.extend(
                                    fetch_all_replies(
                                        youtube, top_id, video_id, category, collected_at, seen_ids, quota_counter
                                    )
                                )
                            else:
                                for rep in item.get("replies", {}).get("comments", []):
                                    rep_id = rep["id"]
                                    if rep_id not in seen_ids:
                                        seen_ids.add(rep_id)
                                        batch.append(
                                            extract_record(
                                                rep_id, rep["snippet"], video_id, category, True, top_id, collected_at
                                            )
                                        )

                    for rec in batch:
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        total_saved += 1
                    out_f.flush()

                    next_page_token = resp.get("nextPageToken")
                    state["page_tokens"][video_id] = next_page_token
                    state["seen_comment_ids"] = list(seen_ids)
                    save_state(state)

                    if not next_page_token:
                        completed_videos.add(video_id)
                        state["completed_videos"] = list(completed_videos)
                        state["page_tokens"].pop(video_id, None)
                        save_state(state)
                        break

                print(f"[DONE] {video_id} ({category}): {pages_fetched} pages | quota={quota_counter[0]}")
            except HttpError as err:
                if err.resp.status == 403 and "commentsDisabled" in str(err):
                    completed_videos.add(video_id)
                    state["completed_videos"] = list(completed_videos)
                    save_state(state)
                elif err.resp.status == 403 and "quotaExceeded" in str(err):
                    save_state(state)
                    break
                else:
                    print(f"[ERROR] {video_id}: HTTP {err.resp.status}")
                    save_state(state)

    print(f"Finished. Saved {total_saved} new comments | Quota used: {quota_counter[0]}")


if __name__ == "__main__":
    main()
