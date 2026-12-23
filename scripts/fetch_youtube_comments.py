import argparse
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

INVISIBLE_CODEPOINTS = {
    "\u200b", "\u200c", "\u200d", "\u200e", "\u200f",
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
    "\u2060", "\u2066", "\u2067", "\u2068", "\u2069", "\ufeff",
}


def hash_author_id(raw_channel_id: Optional[str], secret: str) -> Optional[str]:
    if not raw_channel_id:
        return None
    return hmac.new(secret.encode("utf-8"), raw_channel_id.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def extract_record(
    comment_id: str,
    snippet: Dict,
    meta: Dict,
    is_reply: bool,
    parent_id: Optional[str],
    collected_at: str,
    hash_secret: str,
) -> Dict:
    raw_text = snippet.get("textOriginal") or snippet.get("textDisplay") or ""
    author_obj = snippet.get("authorChannelId") or {}
    return {
        "comment_id": comment_id,
        "video_id": meta["video_id"],
        "region": meta["region"],
        "lang": meta["lang"],
        "category": meta["category"],
        "wave": int(meta["wave"]),
        "is_reply": is_reply,
        "parent_id": parent_id,
        "author_hash": hash_author_id(author_obj.get("value"), hash_secret),
        "text_raw": raw_text,
        "byte_len": len(raw_text.encode("utf-8")),
        "like_count": snippet.get("likeCount", 0),
        "published_at": snippet.get("publishedAt"),
        "updated_at": snippet.get("updatedAt"),
        "collected_at_utc": collected_at,
        "has_non_ascii": any(ord(ch) > 127 for ch in raw_text),
        "has_invisible_char": any(ch in INVISIBLE_CODEPOINTS for ch in raw_text),
    }


def load_state(path: Path) -> Dict:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("lang_counts", {"id": 0, "en": 0})
        return data
    return {"completed_videos": [], "page_tokens": {}, "seen_comment_ids": [], "lang_counts": {"id": 0, "en": 0}}


def save_state(path: Path, state: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def fetch_all_replies(
    youtube,
    parent_id: str,
    meta: Dict,
    collected_at: str,
    seen_ids: set,
    quota_counter: List[int],
    max_quota: int,
    sleep_s: float,
    hash_secret: str,
) -> List[Dict]:
    records: List[Dict] = []
    next_token = None
    while quota_counter[0] < max_quota:
        resp = youtube.comments().list(
            part="snippet",
            parentId=parent_id,
            maxResults=100,
            textFormat="plainText",
            pageToken=next_token,
        ).execute()
        quota_counter[0] += 1
        time.sleep(sleep_s)

        for item in resp.get("items", []):
            cid = item["id"]
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            records.append(extract_record(cid, item["snippet"], meta, True, parent_id, collected_at, hash_secret))

        next_token = resp.get("nextPageToken")
        if not next_token:
            break
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-PII multi-wave bilingual YouTube comment harvester.")
    parser.add_argument("--videos", type=Path, default=Path("videos.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/raw_comments_utf8.jsonl"))
    parser.add_argument("--state", type=Path, default=Path("data/checkpoint_state.json"))
    parser.add_argument("--region", choices=["ID", "US", "ALL"], default="ALL")
    parser.add_argument("--target-raw", type=int, default=100000, help="Cumulative raw comments target per language.")
    parser.add_argument("--max-pages-per-video", type=int, default=15, help="Ceiling cap (~100 top-level comments/page).")
    parser.add_argument("--max-quota", type=int, default=9000)
    parser.add_argument("--sleep", type=float, default=0.12)
    parser.add_argument("--fetch-full-replies", action="store_true", help="Disabled by default for quota efficiency.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.getenv("YOUTUBE_API_KEY")
    hash_secret = os.getenv("AUTHOR_HASH_SECRET")
    if not api_key or not hash_secret:
        raise RuntimeError("YOUTUBE_API_KEY and AUTHOR_HASH_SECRET must be set in .env")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    youtube = build("youtube", "v3", developerKey=api_key)
    state = load_state(args.state)
    completed_videos = set(state["completed_videos"])
    seen_ids = set(state["seen_comment_ids"])
    lang_counts: Dict[str, int] = state["lang_counts"]
    quota_counter = [0]
    total_saved = 0

    with args.videos.open("r", encoding="utf-8") as f:
        video_rows = list(csv.DictReader(f))

    print(
        f"[START] videos={len(video_rows)} | completed={len(completed_videos)} "
        f"| region={args.region} | target_raw={args.target_raw:,} | max_quota={args.max_quota:,} "
        f"| lang_counts={lang_counts}",
        flush=True,
    )

    with args.output.open("a", encoding="utf-8") as out_f:
        for row in video_rows:
            region = row.get("region", "ID").strip()
            lang = row.get("lang", "id").strip()
            if args.region != "ALL" and region != args.region:
                continue
            video_id = row["video_id"].strip()
            if video_id in completed_videos:
                continue
            if lang_counts.get(lang, 0) >= args.target_raw:
                continue
            if quota_counter[0] >= args.max_quota:
                print(f"[STOP] Quota cap ({args.max_quota}) reached.", flush=True)
                break

            meta = {
                "video_id": video_id,
                "region": region,
                "lang": lang,
                "category": row["category"].strip(),
                "wave": row.get("wave", "1").strip(),
            }
            next_page_token = state["page_tokens"].get(video_id)
            pages_fetched = 0

            try:
                while (
                    pages_fetched < args.max_pages_per_video
                    and quota_counter[0] < args.max_quota
                    and lang_counts.get(lang, 0) < args.target_raw
                ):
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
                    time.sleep(args.sleep)

                    batch: List[Dict] = []
                    for item in resp.get("items", []):
                        top = item["snippet"]["topLevelComment"]
                        top_id = top["id"]
                        if top_id not in seen_ids:
                            seen_ids.add(top_id)
                            batch.append(extract_record(top_id, top["snippet"], meta, False, None, collected_at, hash_secret))

                        total_replies = item["snippet"].get("totalReplyCount", 0)
                        if total_replies > 0:
                            if args.fetch_full_replies and total_replies > 5:
                                batch.extend(
                                    fetch_all_replies(
                                        youtube, top_id, meta, collected_at, seen_ids,
                                        quota_counter, args.max_quota, args.sleep, hash_secret,
                                    )
                                )
                            else:
                                for rep in item.get("replies", {}).get("comments", []):
                                    rep_id = rep["id"]
                                    if rep_id not in seen_ids:
                                        seen_ids.add(rep_id)
                                        batch.append(
                                            extract_record(rep_id, rep["snippet"], meta, True, top_id, collected_at, hash_secret)
                                        )

                    for rec in batch:
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    total_saved += len(batch)
                    lang_counts[lang] = lang_counts.get(lang, 0) + len(batch)
                    print(
                        f"[PAGE] {region}/{video_id} p{pages_fetched}/{args.max_pages_per_video} "
                        f"(+{len(batch)}) | {lang}={lang_counts[lang]:,}/{args.target_raw:,} "
                        f"| quota={quota_counter[0]}/{args.max_quota}",
                        flush=True,
                    )

                    next_page_token = resp.get("nextPageToken")
                    state["page_tokens"][video_id] = next_page_token
                    state["seen_comment_ids"] = list(seen_ids)
                    state["lang_counts"] = lang_counts
                    if not next_page_token or pages_fetched >= args.max_pages_per_video:
                        completed_videos.add(video_id)
                        state["completed_videos"] = list(completed_videos)
                        state["page_tokens"].pop(video_id, None)
                        save_state(args.state, state)
                        break
                    save_state(args.state, state)

                print(
                    f"[DONE] {region}/{video_id} ({meta['category']}): {pages_fetched}p | {lang}={lang_counts[lang]} | quota={quota_counter[0]}",
                    flush=True,
                )
            except HttpError as err:
                if err.resp.status == 403 and "commentsDisabled" in str(err):
                    completed_videos.add(video_id)
                    state["completed_videos"] = list(completed_videos)
                    save_state(args.state, state)
                elif err.resp.status == 403 and "quotaExceeded" in str(err):
                    save_state(args.state, state)
                    print("[STOP] YouTube API daily quota exceeded.", flush=True)
                    break
                else:
                    print(f"[ERROR] {video_id}: HTTP {err.resp.status}", flush=True)
                    save_state(args.state, state)

    print(f"Finished. +{total_saved} new comments | Totals={lang_counts} | Quota used={quota_counter[0]}", flush=True)


if __name__ == "__main__":
    main()
