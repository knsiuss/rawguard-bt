# Data Governance, Multi-Wave Harvesting & Reproducibility Policy

**Scope:** Bilingual YouTube Comment Corpus (`ID` + `EN`) for `Byte-JEPA`  
**Compliance Baselines:** YouTube API Services Developer Policies & Indonesia Personal Data Protection Law (**UU PDP No. 27/2022, Art. 15(1)**)

---

## 1. Sampling Design: Why Per-Video Ceiling Caps Beat Pulling All Comments

The collection pipeline (`scripts/discover_videos.py`, `scripts/fetch_youtube_comments.py`) intentionally enforces a **per-video ceiling cap** (e.g., `MAX_PAGES_PER_VIDEO = 15`, up to 1,500 top-level comments per video) rather than exhausting every comment and reply on viral videos. Small videos below the cap are still collected in full (100%).

Three methodological and engineering constraints motivate this cap:

1. **Preventing Power-Law Topic & Channel Skew:** YouTube comment counts follow an extreme power-law distribution. Without a cap, 1–2 viral videos with 30,000+ comments can dominate 60%–70% of the corpus, causing models to overfit channel-specific vocabulary. Sampling **150+ diverse videos × ≤1,500 comments** produces far stronger cross-domain validity than **5 viral videos × 30,000 comments**.
2. **Diminishing Returns from Bot Saturation:** Within a single video thread, spam campaigns typically reuse the same small cluster of bot accounts (`author_hash`) and near-identical templates. Pulling comments #5,000–#20,000 from one video mostly yields duplicates discarded during MinHash deduplication.
3. **YouTube Data API v3 Quota Economics (10,000 Units/Day Free Limit):**
   * `commentThreads.list(part="snippet,replies", maxResults=100)` costs **1 quota unit** per call and returns up to 100 top-level comments *plus* up to 5 inline replies per thread (~100,000 top-level comments ≈ ~1,000 quota units).
   * Setting `FETCH_FULL_REPLIES = True` triggers extra `comments.list` calls (1 unit/page) on every active thread, burning thousands of quota units on organic reply arguments while most gambling/crypto spam bots post top-level comments for maximum visibility. Bulk harvesting therefore defaults to **`FETCH_FULL_REPLIES = False`**.

---

## 2. Multi-Wave Bilingual Harvesting & Anti-Leakage Partition Lock

Because natural spam rates vary across videos and languages (~8%–15% in Indonesian high-traffic channels; often lower in general English channels), raw collection proceeds in **multi-wave video harvests** (`Wave 1, Wave 2, ...`) across stratified categories (`ID`: Gaming, News, Podcast/Entertainment, Sports, Education, Vlog/Opinion; `EN/US`: Finance/Crypto, Tech, News, Podcast, Gaming, Education) until each language's deduplicated pool meets target volume and obfuscated-spam density.

### Strict Pipeline Order (Zero-Leakage Invariant)

| Stage | Operation | Methodological Guardrail |
| :---: | :--- | :--- |
| **1. Multi-Wave Raw Pull** | Fetch comments across non-overlapping `video_id` waves (`ID` & `US`) with per-video ceiling caps and cumulative stopping thresholds (e.g., 100k–250k+ raw comments/language). | **0% keyword filtering** at crawl time; preserves natural comment stream and unseen Unicode obfuscations. |
| **2. Global Deduplication** | Exact deduplication (`comment_id`, `text_raw`) + MinHash LSH near-duplicate filtering. | Prevents identical bot templates from inflating spam counts or leaking across splits. |
| **3. Partition Lock (Before Mining)** | Split deduplicated pool into **`Train Pool`** and **`Holdout Test Pool`** using **author-disjoint grouping (`author_hash`)** + **temporal holdout (`published_at`)** (newest window reserved for Test). | Guarantees 0% author leakage and preserves a **100% natural, unfiltered Test distribution**. |
| **4. Dual Usage of `Train Pool`** | **(a) Unlabeled SSL Corpus:** Feed entire remaining `Train Pool` (50k–200k+ comments) into `Byte-JEPA` pretraining.<br>**(b) Supervised Fine-Tuning Pool:** Run **multi-signal candidate mining** strictly inside `Train Pool` prior to verification. | Unlabeled SSL gets massive scale; supervised training gets rich positive & hard-negative coverage without biasing Test. |

### Multi-Signal Candidate Mining (Strictly Inside `Train Pool` Only)

To avoid lexical selection bias when selecting training samples from a large imbalanced `Train Pool`, combine four independent signals rather than ASCII keywords alone:

1. **Loose Lexical Patterns:** Captures explicit gambling/crypto spam *and* naturally surfaces `anti_judol` / `anti_scam` hard negatives.
2. **UTF-8 / Unicode Anomaly Signals (`has_non_ascii`, `has_invisible_char`, Math Alphanumerics, Cyrillic/Greek mix):** Captures heavy Unicode-obfuscated spam *and* naturally surfaces `benign_unicode` hard negatives.
3. **Funnel / Redirect Patterns:** Captures covert profile, bio, WhatsApp, and Telegram redirects.
4. **Pure Random Baseline Sample:** Preserves standard organic comment distribution.

### Label Quality & Transparency Standard

* **Test Set + Hard-Negative Suite (`ID` & `EN`):** **100% human-verified** strictly following `docs/ANNOTATION_RUBRIC.md`, audited via blind dual annotation (**Cohen's $\kappa \ge 0.80$**). Never apply automated/LLM labels to Test or Hard Negatives.
* **Train Set:** Report corpus statistics transparently (median/IQR/min/max comments per video, natural spam rate in Test vs. enriched rate in Train). If weak/LLM-assisted pre-screening is ever used to scale `Train` beyond manually verified gold sets, it must be explicitly labeled as a *silver-labeled* set and ablated against *gold-only* training on the identical human-verified Test Set.

---

## 3. YouTube API ToS, Privacy & Publication Reproducibility Policy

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
