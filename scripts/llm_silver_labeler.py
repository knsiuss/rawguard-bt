import argparse
import csv
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    from scripts.build_splits import (
        ANNOTATION_COLUMNS,
        LEXICAL_PATTERNS,
        REDIRECT_RE,
        has_catalog_unicode_obfuscation,
        has_lexical_signal,
        has_structural_obfuscation,
        is_empty_or_invisible,
    )
except ImportError:
    from build_splits import (
        ANNOTATION_COLUMNS,
        LEXICAL_PATTERNS,
        REDIRECT_RE,
        has_catalog_unicode_obfuscation,
        has_lexical_signal,
        has_structural_obfuscation,
        is_empty_or_invisible,
    )

PROMPT_VERSION = "annollm-rubric-v1.1-cat-id-en"

SYSTEM_PROMPT = """You are an expert content-moderation annotator for the Byte-JEPA research benchmark.
Follow the Golden Text-Only Rule strictly: decide ONLY from the raw comment string provided.

Label definitions:
- "1" (Promotional / Scam Spam): Comments promoting, recruiting for, or redirecting toward illegal online gambling (Indonesian judol / IOG: slot, gacor, maxwin, togel, RTP, brand+digits like NAME88/NAME777, fabricated payout testimonials, gambling redirects) OR English crypto/investment/recovery/giveaway/casino/phishing scams (WhatsApp/Telegram mentor praise, fake prize claims, bonus phishing).
  Actionable Pointer Overrides Tone: even if framed as sarcasm or humor, if it embeds an active brand name, domain, numeric site code, or direct contact funnel (especially obfuscated), label "1".
- "0" (Organic / Hard Negative): Normal comments, emoji-only comments, benign styled Unicode / non-Latin script / kaomoji praise, gaming discussion (hero, buff, skin, diamond, "gacor aim-nya", traditional mahjong, Zeus mythology), generic anti-gambling or anti-scam warnings/mockery WITHOUT an actionable brand/contact pointer, and non-target spam (e.g., sub4sub, jual akun ML).
- "DROP": Empty, pure whitespace, or invisible control characters only.

Respond strictly with a single JSON object using these keys:
{
  "rationale": "1-2 concise sentences citing observable cues in text_raw",
  "label": "0" | "1" | "DROP",
  "confidence": 0.0 to 1.0,
  "obfuscation_family": "clean" | "homoglyph" | "zero_width" | "leetspeak" | "spacing_symbol" | "mixed",
  "obfuscation_components": "alphabetical '+'-joined families if mixed, else empty string",
  "hard_neg_type": "" | "none" | "benign_unicode" | "anti_judol" | "anti_scam"
}"""

BATCH_SYSTEM_PROMPT = SYSTEM_PROMPT + """

When given a JSON array of items [{"comment_id": "...", "lang": "...", "text_raw": "..."}], respond strictly with a JSON object:
{"items": [{"comment_id": "...", "rationale": "...", "label": "0"|"1"|"DROP", "confidence": 0.0-1.0, "obfuscation_family": "...", "obfuscation_components": "...", "hard_neg_type": "..."}]}
Include every input comment_id exactly once."""

PROMPT_SHA256 = hashlib.sha256(BATCH_SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16]

ANTI_DISCOURSE_RE = re.compile(
    r"\b(?:jangan\s+percaya|awas\s+(?:penipu|judol|scam)|lapor(?:kan)?|berantas|blokir|scammer|100%\s+scam|ignore\s+all|fake\s+bot|bot\s+judol|nice\s+try)\b",
    re.IGNORECASE,
)


def catalog_rule_rater(text: str, lang: str) -> Tuple[str, str]:
    """Deterministic Rater 2 based on docs/OBFUSCATION_CATALOG_ID.md signals."""
    if is_empty_or_invisible(text):
        return "DROP", "empty_or_invisible"

    anti_hit = bool(ANTI_DISCOURSE_RE.search(text))
    lex_hit = has_lexical_signal(text, lang)
    redir_hit = bool(REDIRECT_RE.search(text))
    uni_hit = has_catalog_unicode_obfuscation(text)
    struct_hit = has_structural_obfuscation(text)

    if anti_hit and not redir_hit:
        return "0", "anti_discourse_cue"
    if redir_hit and (lex_hit or uni_hit or struct_hit):
        return "1", "redirect_plus_signal"
    if lex_hit and (uni_hit or struct_hit):
        return "1", "lexical_plus_obfuscation"
    if LEXICAL_PATTERNS.get(lang, LEXICAL_PATTERNS["en"]).search(text) and not anti_hit:
        return "1", "strong_lexical_match"
    return "0", "no_strong_spam_signal"


def extract_json_obj(raw_text: str) -> Dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def normalize_llm_item(parsed: Dict) -> Dict:
    lbl = str(parsed.get("label", "0")).strip().upper()
    if lbl not in {"0", "1", "DROP"}:
        lbl = "0"
    obf_fam = str(parsed.get("obfuscation_family", "clean")).strip()
    if obf_fam not in {"clean", "homoglyph", "zero_width", "leetspeak", "spacing_symbol", "mixed"}:
        obf_fam = "clean"
    conf = float(parsed.get("confidence", 0.5))
    conf = max(0.0, min(1.0, conf))
    hn = str(parsed.get("hard_neg_type", "")).strip()
    if lbl != "0" or hn not in {"", "none", "benign_unicode", "anti_judol", "anti_scam"}:
        hn = ""
    comp = str(parsed.get("obfuscation_components", "")).strip() if obf_fam == "mixed" else ""
    return {
        "label": lbl,
        "confidence": conf,
        "rationale": str(parsed.get("rationale", "")).strip(),
        "obfuscation_family": obf_fam,
        "obfuscation_components": comp,
        "hard_neg_type": hn,
    }


def call_gemini(model: str, api_key: str, user_prompt: str, system_prompt: str = SYSTEM_PROMPT) -> Dict:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return extract_json_obj(text)


def call_openai_compatible(
    model: str,
    api_key: str,
    base_url: str,
    user_prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> Dict:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["choices"][0]["message"]["content"]
    return extract_json_obj(text)


def call_llm_with_retry(
    provider: str,
    model: str,
    api_key: str,
    base_url: str,
    lang: str,
    text_raw: str,
    max_retries: int = 4,
) -> Dict:
    user_prompt = f"Language tag: {lang}\nComment text_raw:\n{text_raw}"
    delay = 2.0
    for attempt in range(max_retries):
        try:
            if provider == "gemini":
                parsed = call_gemini(model, api_key, user_prompt)
            else:
                parsed = call_openai_compatible(model, api_key, base_url, user_prompt)
            return normalize_llm_item(parsed)
        except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, KeyError, IndexError) as exc:
            if attempt == max_retries - 1:
                raise RuntimeError(f"LLM API failed after {max_retries} attempts: {exc}") from exc
            time.sleep(delay)
            delay *= 2.0
    raise RuntimeError("Unreachable")


def call_llm_batch(
    provider: str,
    model: str,
    api_key: str,
    base_url: str,
    batch_rows: List[Dict],
    default_lang: str,
    max_retries: int = 3,
) -> Dict[str, Dict]:
    if len(batch_rows) == 1:
        r = batch_rows[0]
        return {
            r["comment_id"]: call_llm_with_retry(
                provider, model, api_key, base_url, (r.get("lang") or default_lang).strip(), r["text_raw"]
            )
        }

    payload_items = [
        {"comment_id": r["comment_id"], "lang": (r.get("lang") or default_lang).strip(), "text_raw": r["text_raw"]}
        for r in batch_rows
    ]
    user_prompt = json.dumps(payload_items, ensure_ascii=False)
    delay = 2.0
    for attempt in range(max_retries):
        try:
            if provider == "gemini":
                parsed = call_gemini(model, api_key, user_prompt, system_prompt=BATCH_SYSTEM_PROMPT)
            else:
                parsed = call_openai_compatible(model, api_key, base_url, user_prompt, system_prompt=BATCH_SYSTEM_PROMPT)
            raw_items = parsed.get("items") if isinstance(parsed, dict) else None
            if not isinstance(raw_items, list):
                raise ValueError("Missing 'items' list in batch JSON response")
            out: Dict[str, Dict] = {}
            for item in raw_items:
                cid = str(item.get("comment_id", "")).strip()
                if cid:
                    out[cid] = normalize_llm_item(item)
            for r in batch_rows:
                if r["comment_id"] not in out:
                    out[r["comment_id"]] = call_llm_with_retry(
                        provider, model, api_key, base_url, (r.get("lang") or default_lang).strip(), r["text_raw"]
                    )
            return out
        except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, KeyError, IndexError, ValueError):
            if attempt == max_retries - 1:
                break
            time.sleep(delay)
            delay *= 2.0

    return {
        r["comment_id"]: call_llm_with_retry(
            provider, model, api_key, base_url, (r.get("lang") or default_lang).strip(), r["text_raw"]
        )
        for r in batch_rows
    }


def load_existing_audit_log(path: Path) -> Dict[str, Dict]:
    existing: Dict[str, Dict] = {}
    if not path.exists():
        return existing
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            existing[rec["comment_id"]] = rec
    return existing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AnnoLLM-style Explain-Then-Annotate + Selective Verification for Train/Val.")
    parser.add_argument("--input", type=Path, required=True, help="Path to train_val_candidates_{lang}.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits/silver"))
    parser.add_argument("--provider", choices=["gemini", "openai"], default="gemini")
    parser.add_argument("--model", type=str, default=None, help="Default: gemini-2.5-flash or gpt-4o-mini")
    parser.add_argument("--second-model", type=str, default=None, help="Optional second LLM as Rater 2 instead of rule rater.")
    parser.add_argument("--confidence-threshold", type=float, default=0.85)
    parser.add_argument("--batch-size", type=int, default=20, help="Comments per API call (20 = ~10x faster & cheaper).")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.1)
    parser.add_argument(
        "--allow-audit-only",
        action="store_true",
        help="Allow running on test/hard_neg/kappa ONLY to write llm_audit_log for Human-vs-LLM kappa parity (no silver CSVs).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    lower_name = args.input.name.lower()
    if any(tok in lower_name for tok in ("test", "hard_neg", "kappa")) and not args.allow_audit_only:
        raise ValueError(
            f"Refusing to run LLM silver labeling on evaluation/audit file '{args.input.name}'. "
            "Test Set and Hard-Negative Suite MUST remain 100% human-verified. "
            "Pass --allow-audit-only solely for Human-vs-LLM kappa auditing."
        )

    model = args.model or ("gemini-2.5-flash" if args.provider == "gemini" else "gpt-4o-mini")
    api_key = os.getenv("GEMINI_API_KEY") if args.provider == "gemini" else os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    if not api_key:
        env_var = "GEMINI_API_KEY" if args.provider == "gemini" else "OPENAI_API_KEY"
        raise RuntimeError(f"{env_var} environment variable is not set.")

    with args.input.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.max_rows is not None:
        rows = rows[: args.max_rows]
    if not rows:
        raise ValueError(f"No rows found in {args.input}")

    lang = (rows[0].get("lang") or "unknown").strip()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_log_path = args.output_dir / f"llm_audit_log_{lang}.jsonl"
    existing_logs = load_existing_audit_log(audit_log_path)

    pending = [r for r in rows if r["comment_id"] not in existing_logs]
    print(
        f"[SILVER START] file={args.input.name} | rows={len(rows):,} | pending={len(pending):,} "
        f"| provider={args.provider} | model={model} | batch_size={args.batch_size} | conf_thr={args.confidence_threshold}",
        flush=True,
    )

    processed_total = len(rows) - len(pending)
    with audit_log_path.open("a", encoding="utf-8") as log_f:
        for b_start in range(0, len(pending), max(1, args.batch_size)):
            batch = pending[b_start : b_start + max(1, args.batch_size)]
            r1_map = call_llm_batch(args.provider, model, api_key, base_url, batch, lang)
            r2_map = (
                call_llm_batch(args.provider, args.second_model, api_key, base_url, batch, lang)
                if args.second_model
                else {}
            )

            for row in batch:
                cid = row["comment_id"]
                text_raw = row["text_raw"]
                row_lang = (row.get("lang") or lang).strip()
                r1 = r1_map[cid]

                if args.second_model:
                    r2_res = r2_map[cid]
                    r2_label = r2_res["label"]
                    r2_reason = f"llm2:{args.second_model}:{r2_res['confidence']:.2f}"
                else:
                    r2_label, r2_reason = catalog_rule_rater(text_raw, row_lang)

                agreed = (r1["label"] == r2_label) and (r1["confidence"] >= args.confidence_threshold)
                route = "silver_agreed" if agreed else "human_review_queue"

                entry = {
                    "comment_id": cid,
                    "lang": row_lang,
                    "text_raw": text_raw,
                    "provider": args.provider,
                    "model": model,
                    "second_rater": args.second_model or "catalog_rule_rater",
                    "prompt_version": PROMPT_VERSION,
                    "prompt_sha256": PROMPT_SHA256,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "rater1": r1,
                    "rater2_label": r2_label,
                    "rater2_reason": r2_reason,
                    "route": route,
                }
                log_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                existing_logs[cid] = entry
                processed_total += 1

            log_f.flush()
            agreed_cnt = sum(1 for v in existing_logs.values() if v["route"] == "silver_agreed")
            print(
                f"[SILVER {lang.upper()}] {processed_total:,}/{len(rows):,} | silver_agreed={agreed_cnt:,} "
                f"| human_queue={len(existing_logs) - agreed_cnt:,}",
                flush=True,
            )
            if args.sleep > 0:
                time.sleep(args.sleep)

    if args.allow_audit_only:
        print(f"[AUDIT ONLY] Saved LLM audit log -> {audit_log_path}", flush=True)
        return

    silver_rows: List[Dict] = []
    review_rows: List[Dict] = []
    for row in rows:
        entry = existing_logs.get(row["comment_id"])
        if not entry:
            continue
        r1 = entry["rater1"]
        if entry["route"] == "silver_agreed":
            silver_rows.append({
                "comment_id": entry["comment_id"],
                "lang": entry["lang"],
                "text_raw": entry["text_raw"],
                "label": r1["label"],
                "obfuscation_family": r1["obfuscation_family"],
                "obfuscation_components": r1["obfuscation_components"],
                "hard_neg_type": r1["hard_neg_type"],
                "notes": f"silver:{entry['model']}|conf={r1['confidence']:.2f}",
            })
        else:
            review_rows.append({
                "comment_id": entry["comment_id"],
                "lang": entry["lang"],
                "text_raw": entry["text_raw"],
                "label": "",
                "obfuscation_family": "",
                "obfuscation_components": "",
                "hard_neg_type": "",
                "notes": "",
            })

    silver_path = args.output_dir / f"silver_agreed_{lang}.csv"
    queue_path = args.output_dir / f"human_review_queue_{lang}.csv"

    for out_p, data in [(silver_path, silver_rows), (queue_path, review_rows)]:
        with out_p.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ANNOTATION_COLUMNS)
            writer.writeheader()
            writer.writerows(data)

    total_done = len(silver_rows) + len(review_rows)
    pct_silver = round(len(silver_rows) / max(1, total_done) * 100.0, 2)
    print(
        f"[DONE] {lang.upper()} silver_agreed={len(silver_rows):,} ({pct_silver}%) -> {silver_path.name} | "
        f"human_review_queue={len(review_rows):,} -> {queue_path.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
