# Data Governance, Multi-Wave Harvesting & Reproducibility Policy

**Scope:** Bilingual YouTube Comment Corpus (`ID` + `EN`) for `Byte-JEPA`  
**Compliance Baselines:** YouTube API Services Developer Policies & Indonesia Personal Data Protection Law (**UU PDP No. 27/2022, Art. 15(1)**)

---

## 1. Sampling Design: Why Per-Video Ceiling Caps Beat Pulling All Comments

The collection pipeline (`scripts/discover_videos.py`, `scripts/fetch_youtube_comments.py`) intentionally enforces a **per-video ceiling cap** (`--max-pages-per-video 15`, up to ~1,500 top-level comments per video) rather than exhausting every comment and reply on viral videos. Small videos below the cap are still collected in full (100%).

Three methodological and engineering constraints motivate this cap:

1. **Preventing Power-Law Topic & Channel Skew:** YouTube comment counts follow an extreme power-law distribution. Without a cap, 1–2 viral videos with 30,000+ comments can dominate 60%–70% of the corpus, causing models to overfit channel-specific vocabulary. Sampling **150+ diverse videos × ≤1,500 comments** produces far stronger cross-domain validity than **5 viral videos × 30,000 comments**.
2. **Diminishing Returns from Bot Saturation:** Within a single video thread, spam campaigns typically reuse the same small cluster of bot accounts (`author_hash`) and near-identical templates. Pulling comments #5,000–#20,000 from one video mostly yields duplicates discarded during MinHash deduplication.
3. **YouTube Data API v3 Quota Economics (10,000 Units/Day Free Limit):**
   * `commentThreads.list(part="snippet,replies", maxResults=100)` costs **1 quota unit** per call and returns up to 100 top-level comments *plus* up to 5 inline replies per thread (~100,000 top-level comments ≈ ~1,000 quota units).
   * Setting `--fetch-full-replies` triggers extra `comments.list` calls (1 unit/page) on every active thread, burning thousands of quota units on organic reply arguments while most gambling/crypto spam bots post top-level comments for maximum visibility. Bulk harvesting therefore defaults to **`--fetch-full-replies` disabled (`False`)**.

---

## 2. Target Raw Corpus Funnel, Quota Budget & Wave Stopping Criteria

### 2.1 Target Raw Volume Funnel (Pre-Processing → SSL & Benchmark Pool)

Because YouTube spam bots are highly repetitive, raw comment streams shrink by **35%–45%** after empty-string filtering, exact deduplication, and MinHash LSH near-duplicate removal. Target raw harvesting is therefore set to **300,000–350,000 combined raw comments** (**150,000 `ID`** + **150,000–200,000 `EN`**):

| Pipeline Stage | Indonesian (`ID`) | English (`EN / US`) | Combined Total | Technical Notes |
| :--- | :---: | :---: | :---: | :--- |
| **1. Raw Pull (Target Pool)** | **150,000** | **150,000 – 200,000** | **300,000 – 350,000** | ~120–180 videos/lang, ceiling cap ≤1,500 top-level comments/video, `FETCH_FULL_REPLIES=False`. |
| **2. Empty / Non-Target Filter** *(~8%–12%)* | −15,000 | −20,000 | −35,000 | Drops empty/whitespace/zero-width-only strings and off-target script noise. |
| **3. Exact + MinHash LSH Dedup** *(~25%–35%)* | −45,000 | −55,000 | −100,000 | Collapses repetitive bot templates and generic boilerplate (*"first!"*, *"mantap"*). |
| **4. Clean Unique Pool** *(~55%–60% retained)* | **~90,000** | **~100,000 – 120,000** | **~190,000 – 210,000** | Feeds **`Byte-JEPA` SSL pretraining** (~20–30M bytes, optimal for H100 BF16) after locking out `Test`. |
| **5. Estimated Unique In-the-Wild Spam** | **~4,000 – 8,000** *(~4%–9%)* | **~3,000 – 6,000** *(~2.5%–5%)* | **~7,000 – 14,000** | Sufficient unique spam across disjoint `author_hash` groups for natural Test + Fine-Tuning + wild LOOFO. |
| **YouTube Data API v3 Cost** | ~1,600 units | ~2,100 units | **~3,700 units** | Fits comfortably within **~37% of a single day's free quota** (10,000 units/day). |

*Why EN carries a larger raw buffer:* Natural obfuscated-spam density on general US entertainment channels (~1%–3%) is typically lower than Indonesian gaming/news/podcast channels (~6%–12%), concentrating more heavily in Finance/Crypto, Tech, News, and Podcast videos.

### 2.2 Multi-Wave Stopping Criteria (Automated via `scripts/audit_raw_pool.py`)

Harvesting executes in **2–3 incremental waves** rather than guessing volume up front:

1. **Wave 1 (Baseline Pull):** Collect **100,000 raw `ID` + 100,000 raw `EN`** (~2,100 API units), then run `python scripts/audit_raw_pool.py`.
2. **Verify Three Stopping Thresholds (Per Language):**
   * `unique_clean_comments >= 80,000`
   * `estimated_unique_spam_candidates >= 4,000` *(raise to `>= 8,000` via `--min-spam-candidates 8000` if targeting larger supervised pools)*
   * `estimated_benign_unicode_candidates >= 1,000` *(guarantees sufficient Hard-Negative supply)*
3. **Wave 2+ (Targeted Expansion):** If any criterion fails, discover non-overlapping `video_id`s in the highest-yield categories (`--wave 2`, +50,000 raw per language), append to `data/raw_comments_utf8.jsonl`, and re-audit until all thresholds pass—**strictly before locking `Test` splits**.

---

## 3. Anti-Leakage Partition Lock, Labeling Budget & Multi-Signal Candidate Mining

### Strict Pipeline Order (Zero-Leakage Invariant)

| Stage | Operation | Methodological Guardrail |
| :---: | :--- | :--- |
| **1. Multi-Wave Raw Pull** | Fetch comments across non-overlapping `video_id` waves (`ID` & `US`) with per-video ceiling caps and cumulative stopping caps. | **0% keyword filtering** at crawl time; preserves natural comment stream and unseen Unicode obfuscations. |
| **2. Global Deduplication** | Exact deduplication (`comment_id`, `text_raw`) + MinHash LSH near-duplicate filtering (`threshold=0.85`). | Prevents identical bot templates from inflating spam counts or leaking across splits. |
| **3. Partition Lock (Before Mining)** | Split deduplicated pool into **`Train Pool`** and **`Holdout Test Pool`** using **author-disjoint grouping (`author_hash`)** + **temporal holdout (`published_at`)** (newest window reserved for Test). | Guarantees 0% author leakage and preserves a **100% natural, unfiltered Test distribution**. |
| **4. Dual Usage of `Train Pool`** | **(a) Unlabeled SSL Corpus:** Feed entire remaining `Train Pool` (excluding `Holdout Test Pool` and deduplicated drops, ~160k–180k comments) into `Byte-JEPA` pretraining.<br>**(b) Supervised Fine-Tuning Pool:** Run **multi-signal candidate mining** strictly inside `Train Pool` prior to human verification. | Unlabeled SSL gets massive scale; supervised training gets rich positive & hard-negative coverage without biasing Test. |

### Labeled Budget & Two-Annotator Audit Allocation

Not all 300k–350k raw comments are labeled (~95% remain unlabeled for Stage-1 `Byte-JEPA` pretraining). The standard bilingual labeling budget is **~5,400 labeled comments per language** (**10,800 total**, i.e., **~5k ID + ~5k EN** combined across `1` and `0`—not 5k spam alone):

| Partition | Indonesian (`ID`) | English (`EN`) | Total | Labeling Scope & Owner |
| :--- | :---: | :---: | :---: | :--- |
| **Train + Val** | 3,500 | 3,500 | **7,000** | Primary annotator (~20%–25% spam density; optional *Gold Compact* floor: 2,000/lang = 4,000 total). |
| **Natural Test Set** | 1,500 | 1,500 | **3,000** | Primary annotator (100% human-verified, unfiltered natural imbalance). |
| **Hard-Negative Suite** | 400 | 400 | **800** | Primary annotator (200 `benign_unicode` + 200 `anti_judol`/`anti_scam` per language). |
| **Total Labeled** | **5,400** | **5,400** | **10,800** | **~5k ID + ~5k EN** combined labels. |
| **Blind $\kappa$ Audit Subset** *(overlap inside Test + HN)* | 300 | 300 | **600** | **Second annotator** (blind dual-label on a stratified subset of the 3,800 Test+HN items—not extra rows). |

### Multi-Signal Candidate Mining (Strictly Inside `Train Pool` Only)

To avoid lexical selection bias when selecting training samples from a large imbalanced `Train Pool`, combine four independent signals rather than ASCII keywords alone:

1. **Loose Lexical Patterns:** Captures explicit gambling/crypto spam *and* naturally surfaces `anti_judol` / `anti_scam` hard negatives.
2. **UTF-8 / Unicode Anomaly Signals (`has_non_ascii`, `has_invisible_char`, Math Alphanumerics, Cyrillic/Greek mix):** Captures heavy Unicode-obfuscated spam *and* naturally surfaces `benign_unicode` hard negatives.
3. **Funnel / Redirect Patterns:** Captures covert profile, bio, WhatsApp, and Telegram redirects.
4. **Pure Random Baseline Sample:** Preserves standard organic comment distribution.

### Label Quality & Transparency Standard

* **Test Set + Hard-Negative Suite (`ID` & `EN`):** **100% human-verified** strictly following `docs/ANNOTATION_RUBRIC.md`, audited via blind dual annotation (**Cohen's $\kappa \ge 0.80$**). Never apply automated/LLM labels to Test or Hard Negatives.
* **Train Set:** Report corpus statistics transparently (median/IQR/min/max comments per video, byte-length percentiles `p50/p90/p95/p99/max`, natural spam rate in Test vs. enriched rate in Train). If weak/LLM-assisted pre-screening is ever used to scale `Train` beyond manually verified gold sets, it must be explicitly labeled as a *silver-labeled* set and ablated against *gold-only* training on the identical human-verified Test Set.

---

## 4. YouTube API ToS, Privacy & Publication Reproducibility Policy

### Can This Research Be Published in Scopus Q1/Q2?

**Yes.** Standard YouTube API Services Developer Policies prohibit **publicly redistributing raw YouTube comment text (`text_raw`)** and storing unrefreshed API caches indefinitely—not conducting or publishing academic research. Leading NLP and security venues (ACL, EMNLP, IEEE, Elsevier, Springer) resolve this via the **Dehydrated Dataset (ID-Only) Protocol**.

### Artifact Release Matrix

| Artifact | Public Release Allowed? | Governance & Reproducibility Rule |
| :--- | :---: | :--- |
| **Paper Manuscript, Metrics, Aggregated Statistics & Anonymized Error Examples** | **Yes** | Standard academic reporting; short illustrative examples are sanitized of personal identifiers. |
| **Full Source Code (`Byte-JEPA`, Baselines, SSL Controls, Orthogonal LOOFO Generators, Evaluation Scripts)** | **Yes** | Released openly (MIT/Apache-2.0) upon camera-ready publication. |
| **Dehydrated Benchmark Splits (`comment_id`, `video_id`, `lang`, `label`, `split`, `obfuscation_family`, `hard_neg_type` — zero `text_raw`)** | **Yes** | Industry-standard compliant release; researchers rehydrate via their own YouTube Data API v3 key. |
| **Synthetic Orthogonal LOOFO Testbed & Self-Authored Hard Negatives** | **Yes** | Non-YouTube/authored test artifacts released in full for deterministic verification. |
| **Secondary Open-License Validation (Optional Supplement)** | **Yes** | Applying our LOOFO suite to a public open-license spam/SMS/comment benchmark mitigates YouTube comment deletion (*link rot*) so reviewers can reproduce full adversarial comparisons years later. |
| **Raw YouTube Dumps (`data/raw_comments_utf8.jsonl`) & `.env` Secrets** | **No (Strictly Local/Private)** | Hard-excluded via `.gitignore`; never pushed to GitHub, Kaggle, or Hugging Face. Processed locally during the experimental window under **UU PDP No. 27/2022 Art. 15(1)** (scientific research exception) and YouTube API's 30-day refresh/retention boundary. |

### Zero-PII Handling

* Raw channel IDs, display names, and profile URLs are never persisted to disk.
* `authorChannelId` is hashed at ingestion via salted one-way **HMAC-SHA256** (`author_hash`, 16-char truncated hex) strictly for author-disjoint splitting and excluded from all model inputs.
