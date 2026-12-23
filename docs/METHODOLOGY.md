# Methodology & Strict Phase-Gated Execution Protocol (`Byte-JEPA`)

**Status:** Execution Blueprint Locked (Aligned with `RESEARCH_SCOPE.md` Rev 3, `ANNOTATION_RUBRIC.md` v1.1, and `DATA_GOVERNANCE_AND_HARVESTING.md`)  
**Target Compute:** NVIDIA H100 (80 GB VRAM, BF16 + SDPA/Flash Attention, dynamic batch padding)  
**Rule of Execution:** **Zero Skipping.** Every phase has explicit prerequisites, deterministic scripts/modules, and hard **Gate Checks**. Do not advance to Phase $N+1$ until every assertion in Gate $N$ passes.

![Byte-JEPA End-to-End Methodology and Strict Phase-Gated Execution Pipeline](assets/fig5_methodology_pipeline.svg)

---

## 0. Master Phase-Gate Dependency Map

| Phase | Core Objective | Module / Script (`[READY]` vs `[BUILD]`) | Hard Exit Gate (Must Pass Before Next Phase) | Forbidden Shortcut |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Multi-Wave Bilingual Harvesting (`ID` + `US`) | `[READY]` `scripts/discover_videos.py`<br>`[READY]` `scripts/fetch_youtube_comments.py`<br>`[READY]` `scripts/audit_raw_pool.py` | **Gate 1:** `logs/raw_pool_audit.json` reports `verdict == "PASS"` for both `id` and `en` (`unique >= 80k`, `spam_cand >= 4k`, `benign_uni >= 1k`). | Filtering comments by keywords during crawling; skipping Wave 2 when audit fails. |
| **2** | Global Dedup, Partition Lock & Labeling | `[BUILD]` `scripts/build_splits.py`<br>`[BUILD]` `scripts/compute_kappa.py` | **Gate 2:** 0% `author_hash` overlap; temporal holdout intact; natural imbalanced Test (`1.5k ID + 1.5k EN`); Hard-Neg Suite (`400 ID + 400 EN`); blind dual-annotation **Cohen's $\kappa \ge 0.80$** per `ANNOTATION_RUBRIC.md` v1.1. | Mining or enriching before locking `Test`; using LLM auto-labels on `Test` or `Hard Negatives`; balancing `Test` to 50:50. |
| **3** | Raw UTF-8 Pipeline, Codepoint Masking & Orthogonal Obfuscators | `[BUILD]` `src/data/utf8_pipeline.py`<br>`[BUILD]` `src/data/obfuscators.py`<br>`[BUILD]` `tests/test_utf8_and_loofo.py` | **Gate 3:** Unit tests pass: 0 mid-codepoint slices on Head+Tail truncation & span masks; 0% overlap between Pretraining Cross-View families and LOOFO Test families. | Applying `NFKC`/lowercasing to tokenizer-free inputs; slicing raw byte tensors blindly at index 1024. |
| **4** | Stage-1 SSL Pretraining (`Byte-JEPA` + SSL Controls) | `[BUILD]` `src/models/byte_jepa.py`<br>`[BUILD]` `src/models/ssl_controls.py`<br>`[BUILD]` `src/metrics/rankme.py`<br>`[BUILD]` `src/train_ssl.py` | **Gate 4:** All SSL runs (`Byte-MLM`, `Contrastive`, `Byte-JEPA Mask-Only`, `Byte-JEPA Cross-View`, `EMA-only`, `VICReg-only`) converge cleanly with non-collapsing **RankMe** curves and logged Frozen Linear Probe MCC. | Computing VICReg after L2 normalization; skipping `Mask-Only` or `EMA-only` ablations. |
| **5** | Stage-2 Supervised Fine-Tuning & Cross-Paradigm Baselines | `[BUILD]` `src/models/baselines.py`<br>`[BUILD]` `src/train_classifier.py` | **Gate 5:** All baselines & SSL checkpoints fine-tuned across **5 fixed seeds** (`42, 1337, 2024, 2025, 2026`), label-efficiency sweep (`10/25/50/100%`), and `512 vs 1024B` sensitivity; decision thresholds tuned on `Val` only. | Applying SMOTE oversampling; tuning thresholds on `Test`; keeping EMA/Predictor active during inference timing. |
| **6** | Multi-Regime Evaluation, Latent Audits, Stats & Dehydrated Release | `[BUILD]` `src/eval_suite.py`<br>`[BUILD]` `src/stats_tests.py`<br>`[BUILD]` `scripts/export_dehydrated.py` | **Gate 6:** Full tables generated (Natural Test, `ID↔EN` Zero-Shot, Suites 3A/3B/3C separating pure single-family LOOFO vs. `mixed`, Hard-Neg FPR, RankMe/Geometry, Latency, McNemar & ASO) + Dehydrated export verified with **0 `text_raw` columns**. | Mixing `mixed` compound samples into pure single-family LOOFO tables; reporting Accuracy/ROC-AUC as primary metric; pushing raw YouTube text to GitHub. |

---

## Phase 1: Multi-Wave Bilingual Harvesting & Automated Audit

### 1.1 Exact Execution Steps

1. **Environment Check:** Verify `.env` contains `YOUTUBE_API_KEY` and a 32+ byte random `AUTHOR_HASH_SECRET`. Confirm `data/` and `.env` remain excluded in `.gitignore`.
2. **Wave 1 Discovery & Collection (`100k ID + 100k EN`):**
   ```bash
   python scripts/discover_videos.py --region ALL --wave 1 --per-category 25
   python scripts/fetch_youtube_comments.py --region ALL --target-raw 100000 --max-pages-per-video 15
   python scripts/audit_raw_pool.py
   ```
3. **Inspect `logs/raw_pool_audit.json`:** Check `verdict`, `category_yield`, `retention_pct`, and byte-length percentiles (`p50, p90, p95, p99, max`, `% <= 512B`, `% <= 1024B`) per language.
4. **Wave 2+ Targeted Expansion (if `verdict == "NEEDS_NEXT_WAVE"`):**
   * Target the language/categories with the highest yield until total raw volume reaches **150k ID + 150k–200k EN** (300k–350k combined):
   ```bash
   python scripts/discover_videos.py --region US --wave 2 --per-category 25 --search-queries "crypto news" "bitcoin analysis" "personal finance podcast"
   python scripts/fetch_youtube_comments.py --region US --target-raw 175000 --max-pages-per-video 15
   python scripts/audit_raw_pool.py
   ```
   *(Repeat for `ID` with `--target-raw 150000` if `ID` has not yet passed all three criteria.)*

### 1.2 Gate 1 Checklist (Stop Until All Pass)
- [ ] `data/raw_comments_utf8.jsonl` contains both `lang == "id"` and `lang == "en"`.
- [ ] `logs/raw_pool_audit.json` reports `verdict == "PASS"` for both `id` and `en`.
- [ ] Byte-length percentile table (`p50/p90/p95/p99/max` for all comments and `non_ascii` subgroup) is archived for Paper Table 1 (Dataset Statistics).
- [ ] Zero raw PII fields (`authorDisplayName`, raw `authorChannelId`) exist in `data/raw_comments_utf8.jsonl`.

---

## Phase 2: Global Deduplication, Zero-Leakage Partition Lock & Annotation

### 2.1 Strict Non-Reversible Pipeline (`scripts/build_splits.py`)

Execute these four operations **in exact order**:

1. **Empty / Invisible Drop:** Discard records where stripping whitespace and invisible codepoints (`U+200B–U+200F`, `U+202A–U+202E`, `U+2060`, `U+2066–U+2069`, `U+FEFF`) leaves length `0`.
2. **Global Deduplication:**
   * Exact dedup on `comment_id`, then exact dedup on `text_raw` (preserving earliest `published_at`).
   * Near-duplicate dedup via **MinHash LSH** (4-char shingles, `num_perm=64`, Jaccard threshold `0.85`).
3. **Partition Lock (STRICTLY BEFORE ANY MINING OR LABELING):**
   * For each language independently (`id`, `en`):
     1. Sort unique records by `published_at`. Reserve the newest temporal tail (~15% of unique comments) as the candidate **`Holdout Test Pool`** (excluded from Stage-1 SSL pretraining to prevent test contamination and author leakage).
     2. Collect every `author_hash` appearing in the `Holdout Test Pool` and **purge all records by those authors from the `Train Pool`** (guaranteeing strict author-disjointness + temporal separation).
     3. Draw **`Test Set` (1,500 ID + 1,500 EN)** via pure uniform random sampling from `Holdout Test Pool` (**0% filtering, 100% natural class imbalance**).
     4. Split remaining `Train Pool` into **`SSL Unlabeled Corpus`** (all remaining clean unique comments, ~160k–180k combined across `id` + `en`, 0 labels required) and **`Train/Val Candidate Pool`** (using `GroupStratifiedKFold` on `author_hash` so `Val` is also author-disjoint from `Train`).
4. **Multi-Signal Candidate Mining (Strictly Inside `Train/Val Pool` Only):**
   * Sample candidates for human annotation using 4 parallel signals (loose lexical patterns, UTF-8/Unicode anomalies, funnel/redirect cues, and pure uniform random baseline) to yield **~5,400 labeled comments per language (~10,800 total; ~5k ID + ~5k EN combined labels, not 5k spam alone)**:
     * **Train + Val Labeled Target:** `3,500 ID + 3,500 EN` (`7,000` total; ~20%–25% spam density for strong supervision while preserving organic diversity; optional *Gold Compact* floor: `2,000 ID + 2,000 EN`).
     * **Hard-Negative Suite Target:** `400 ID + 400 EN` (`800` total = 200 `benign_unicode` + 200 `anti_judol`/`anti_scam` per language, drawn strictly from `Holdout Test Pool` / disjoint authors).

### 2.2 Human Verification & Cohen's $\kappa$ Audit (`scripts/compute_kappa.py`)
1. Export annotation sheets containing **only `comment_id`, `lang`, and `text_raw`** (enforcing the **Golden Text-Only Rule** from `docs/ANNOTATION_RUBRIC.md` v1.1).
2. Annotate `Test Set` (3,000) and `Hard-Negative Suite` (800) with **100% human verification** plus diagnostic tags (`obfuscation_family` following strict single-family exclusivity, `obfuscation_components` for `mixed`, and `hard_neg_type`).
3. Perform **blind dual annotation** by the second annotator on **300–500 stratified samples per language** (a subset drawn *from* the 3,800 `Test + Hard Negatives` items, not additional rows). Compute Cohen's $\kappa$; resolve all disagreements via adjudication and version any new edge case into `docs/ANNOTATION_RUBRIC.md`.

### 2.3 Gate 2 Checklist (Stop Until All Pass)
- [ ] Automated assertion passes: `len(train_authors & val_authors) == 0` and `len((train_authors | val_authors) & test_authors) == 0`.
- [ ] Automated assertion passes: zero exact `text_raw` overlap across `SSL/Train`, `Val`, and `Test`.
- [ ] `Test Set` class ratio is completely natural (documented as-is; never balanced to 50:50).
- [ ] Blind dual-annotation reliability passes **Cohen's $\kappa \ge 0.80$** for both `id` and `en`.

---

## Phase 3: Normalizer-Free UTF-8 Byte Pipeline, Codepoint Masking & Orthogonal Obfuscators

### 3.1 Raw UTF-8 Encoding & Codepoint-Safe Truncation (`src/data/utf8_pipeline.py`)

* **Zero Normalization:** `text_raw.encode("utf-8")` maps directly to raw byte values `0–255` shifted by ByT5's offset (`+3`, reserving `0=PAD`, `1=EOS`, `2=UNK`). No `NFKC`, no lowercasing, no symbol stripping.
* **Sequence Budget (`L_max = 1024` bytes):** Enabled natively by `google/byt5-small`'s relative position bias, paired with **dynamic batch padding** (and length bucketing) on H100 so short comments avoid quadratic compute waste.
* **Codepoint-Safe Head 75% + Tail 25% Truncation:** Whenever `len(raw_bytes) > L_max`:
  * Take head budget $L_h = \lfloor 0.75 \cdot (L_{\max} - 1) \rfloor$ and tail budget $L_t = (L_{\max} - 1) - L_h$.
  * **Head boundary adjustment:** Step backward while the next byte is a UTF-8 continuation byte (`(b & 0xC0) == 0x80`) so the head never terminates mid-codepoint.
  * **Tail boundary adjustment:** Step forward while the first byte of the tail is a continuation byte (`(b & 0xC0) == 0x80`) so the tail always begins on a valid UTF-8 lead byte.
  * Concatenate `head_bytes + tail_bytes + [EOS]`.

### 3.2 UTF-8 Codepoint-Aligned Anomaly-Aware Span Masking

Given UTF-8 byte sequence $x = (b_1, \dots, b_L)$:
1. Parse byte indices into exact **codepoint spans** $C = [(s_1, e_1), \dots, (s_M, e_M)]$ where each $(s_j, e_j)$ covers 1–4 bytes of a single Unicode codepoint.
2. Assign sampling weight $w_j$ to each codepoint $j$:
   * $w_j = 3.0$ if codepoint $j$ is non-ASCII (`ord(ch) > 127`) or invisible/control, else $w_j = 1.0$.
3. Sample $K \in \{2, 3, 4\}$ non-overlapping **target blocks** $B_1, \dots, B_K$ (each spanning 15%–25% of total codepoints, total masked ratio ~40%–50%), where start and end indices snap strictly to codepoint boundaries $(s_j, e_{j'})$.
4. **Why:** Prevents multibyte lead/continuation byte leakage (`0xF0 0x9D ...`) and forces the predictor to infer obscured Unicode payloads from surrounding semantic context.

### 3.3 Orthogonal Obfuscation Disjointness (`src/data/obfuscators.py`)

Implement two **strictly disjoint** generator modules verified by unit tests:

| Module | Allowed Families | Usage Scope |
| :--- | :--- | :--- |
| **`PretrainCrossViewObfuscator`** | **Encoding & Visual-Script Noise ONLY:** Zero-width / Bidi injection (`U+200B`, `U+200C`, `U+200D`, `U+2060`), Mathematical Alphanumeric / decorative Unicode font mapping, Cross-script homoglyphs (Cyrillic/Greek lookalikes). | Stage-1 SSL pretraining (`Byte-JEPA Cross-View` only). **Never used in LOOFO Test.** |
| **`LOOFOTestObfuscator`** | **Morphological & Segmentation Noise ONLY:** Phonetic leetspeak (`a→4, e→3, i→1, o→0, s→5, t→7`), intra-word punctuation/whitespace segmentation (`g.a.c.o.r`, `T e l e g r a m`), character transposition & repetition (`gacoorr`). Evaluated strictly as pure single-family slices (Suite 3A) alongside natural slices (Suites 3B & 3C). | Phase 6 Zero-Shot LOOFO evaluation ONLY. **Never seen during Stage-1 SSL or Stage-2 training.** |

### 3.4 Gate 3 Checklist (Stop Until All Pass)
- [ ] `pytest tests/test_utf8_and_loofo.py` passes 100%:
  * Truncated byte sequences always decode cleanly via `.decode("utf-8", errors="strict")`.
  * Every masked span starts and ends on valid UTF-8 codepoint boundaries.
  * Family registry asserts zero intersection between `PretrainCrossViewObfuscator` and `LOOFOTestObfuscator`.

---

## Phase 4: Stage-1 Self-Supervised Pretraining (`Byte-JEPA` & Controlled SSL Matrix)

### 4.1 `Byte-JEPA` Architecture & Mathematical Objective (`src/models/byte_jepa.py`)

1. **Backbone Initialization:** Load `google/byt5-small` **encoder only** (12 Transformer blocks, $d_{\text{model}} = 1472$, ~217M encoder params).
2. **Dual Encoders:**
   * **Context Encoder ($f_\theta$, trainable):** Encodes the masked view $\tilde{x}_{\text{ctx}}$ (for `Mask-Only`: raw $x$ with target blocks $B_k$ replaced by learnable mask byte/embedding; for `Cross-View`: $\tilde{x} = \text{PretrainCrossViewObfuscator}(x)$ with aligned target blocks masked).
   * **Target Encoder ($f_{\bar{\theta}}$, stop-gradient EMA):** Encodes the intact clean sequence $x$. Updated every optimizer step with cosine momentum schedule $\tau_t \in [0.996, 1.0]$:
     $$\bar{\theta} \leftarrow \tau_t \bar{\theta} + (1 - \tau_t)\theta$$
3. **Target Block Latent Extraction:** For each target block $B_k$, compute mean-pooled contextualized target latent $Y_k = \text{LayerNorm}\big(\frac{1}{|B_k|}\sum_{i \in B_k} f_{\bar{\theta}}(x)_i\big) \in \mathbb{R}^{d}$.
4. **Positional Latent Predictor ($g_\phi$):** A lightweight 3-layer bidirectional Transformer ($d_{\text{pred}} = 384$, 6 heads, linear projection down from $1472 \to 384$ and back $384 \to 1472$) taking context states + learnable mask tokens tagged with target block relative positions to output predicted block latents $\hat{Y}_k \in \mathbb{R}^{d}$.
5. **Composite Loss (`MSE + Pre-L2 VICReg`):**
   Flatten all predicted block vectors in the batch into $\hat{Z} \in \mathbb{R}^{N \times d}$ and target block vectors into $Z \in \mathbb{R}^{N \times d}$ (**strictly BEFORE any L2 unit-sphere normalization**):
   $$\mathcal{L}_{\text{SSL}} = \frac{1}{N} \sum_{n=1}^{N} \|\hat{Z}_n - Z_n\|_2^2 + \mu \big[v(\hat{Z}) + v(Z)\big] + \nu \big[c(\hat{Z}) + c(Z)\big]$$
   where:
   $$v(Z) = \frac{1}{d}\sum_{j=1}^{d} \max\Big(0,\; \gamma_{\text{std}} - \sqrt{\text{Var}(Z_{\cdot, j}) + 10^{-4}}\Big), \qquad c(Z) = \frac{1}{d}\sum_{i \neq j} \big[\text{Cov}(Z)\big]_{i,j}^2$$
   Default hyperparameters: $\gamma_{\text{std}} = 1.0$, $\mu = 1.0$ (tuned in $\{0.5, 1.0, 2.0\}$ via RankMe), $\nu = 0.04$ (preserving the 25:1 variance-to-covariance ratio of Bardes et al., ICLR 2022).

### 4.2 Continuous Collapse Diagnostic (`RankMe` — `src/metrics/rankme.py`)

At the end of every SSL epoch, extract frozen mean-pooled `Val` embeddings $H \in \mathbb{R}^{N_{\text{val}} \times d}$ in **`float32`**, compute singular values $\sigma_1, \dots, \sigma_r$ via `torch.linalg.svdvals`, normalize $p_k = \sigma_k / (\sum_j \sigma_j + 10^{-7})$, and log:
$$\text{RankMe}(H) = \exp\left(-\sum_{k=1}^{r} p_k \log(p_k + 10^{-7})\right)$$

### 4.3 Controlled SSL & Ablation Runs (Identical Backbone, Unlabeled Corpus & Compute Budget)

| Run ID | Model Variant | Purpose |
| :--- | :--- | :--- |
| `ssl_mlm` | `ByT5-Encoder` + Byte-MLM (surface reconstruction) | Paradigm baseline: tests surface-noise capacity waste. |
| `ssl_contrastive` | `ByT5-Encoder` + SimCSE / InfoNCE (in-batch negatives) | Paradigm baseline: tests false-negative collisions on repetitive spam. |
| `jepa_mask_only` | `Byte-JEPA (Mask-Only)` (EMA + Predictor + VICReg, 0% synthetic obf.) | Controls for *Objective vs. Recipe* and synthetic-artifact overfitting. |
| `jepa_cross_view` | **`Byte-JEPA (Cross-View)` (Proposed)** (EMA + Predictor + VICReg) | Full proposed method. |
| `ablate_ema_only` | `Byte-JEPA (Cross-View)` with $\mu = \nu = 0$ (EMA only) | Isolates dimensional collapse prevented by VICReg (audited via RankMe). |
| `ablate_vicreg_only` | `Byte-JEPA (Cross-View)` without EMA (shared online target + VICReg) | Isolates stability gain of EMA target encoder. |
| `ablate_rand_mask` | `Byte-JEPA (Cross-View)` with raw random byte masking (non-codepoint) | Isolates benefit of UTF-8 codepoint-aligned masking. |

### 4.4 H100 Pretraining Hyperparameters (Shared Across All SSL Runs)
* **Precision & Attention:** `bfloat16` mixed precision + PyTorch SDPA / Flash Attention.
* **Optimizer:** `AdamW` ($\beta_1=0.9, \beta_2=0.95$, weight decay `0.05`), cosine LR schedule with 5% linear warmup, peak LR `1e-4` (predictor `3e-4`), gradient clipping `1.0`.
* **Batch & Epochs:** Effective batch size `256` (dynamic length-bucketed micro-batches + grad accumulation), `5–10` epochs over ~160k–180k bilingual unlabeled comments.

### 4.5 Gate 4 Checklist (Stop Until All Pass)
- [ ] All 7 SSL/ablation checkpoints saved under `checkpoints/ssl/<run_id>/`.
- [ ] Per-epoch `RankMe` logs show no dimensional collapse in `jepa_mask_only` and `jepa_cross_view` (and quantitatively compare `ablate_ema_only` vs `jepa_cross_view`).
- [ ] **Frozen Linear Probe** (logistic regression / single linear layer on frozen SSL encoder) evaluated on `Val` + `LOOFO-Val` confirms representation quality before fine-tuning.

---

## Phase 5: Stage-2 Supervised Fine-Tuning & Cross-Paradigm Baselines

### 5.1 Zero-Overhead Classification Head & Loss (`src/train_classifier.py`)

1. **Discard SSL Overhead:** Drop $f_{\bar{\theta}}$ and $g_\phi$. Retain only $f_\theta$ (`ByT5-Encoder`) + attention-masked mean pooling + Dropout(`0.1`) + linear layer ($1472 \to 1$).
2. **Loss Function — Label-Smoothed Binary Focal Loss** (no SMOTE):
   $$\mathcal{L}_{\text{cls}} = -\alpha_t (1 - p_t)^\gamma \Big[\tilde{y}\log(\sigma(z)) + (1 - \tilde{y})\log(1 - \sigma(z))\Big], \quad \tilde{y} = y(1 - \epsilon) + 0.5\epsilon$$
   with $\alpha = 0.75$ (for positive spam class), $\gamma = 2.0$, $\epsilon = 0.05$.
3. **Training Protocol:** `AdamW` (LR `3e-5` encoder, `3e-4` head, cosine decay, 10% warmup, 5 epochs, early stopping on `Val` MCC), repeated across **5 fixed random seeds** `{42, 1337, 2024, 2025, 2026}`.
4. **Threshold Selection:** Calibrate binary decision threshold $\theta^*$ strictly on **`Val` MCC** per seed; freeze $\theta^*$ before touching `Test`, `LOOFO`, or `Hard Negatives`.

### 5.2 Complete Model Matrix (5 Seeds Each)

1. **Sparse Non-Neural:** TF-IDF Char N-Gram (3–5) + LinearSVC & LightGBM.
2. **Local Byte-Level:** Raw UTF-8 Byte-CNN (standalone, `src/models/rawguard_bt.py`).
3. **Multilingual Subword Baseline:** `xlm-roberta-base` (**Raw** and **+NFKC / UTS #39** control).
4. **Monolingual Subword Specialists:** `indolem/indobertweet-base-uncased` (ID, Raw & +NFKC/UTS #39) and `microsoft/deberta-v3-base` (EN, Raw & +NFKC/UTS #39).
5. **Tokenizer-Free Supervised:** `google/byt5-small` encoder (no SSL).
6. **All Phase 4 SSL Checkpoints:** `ssl_mlm`, `ssl_contrastive`, `jepa_mask_only`, `jepa_cross_view`, plus ablations.

### 5.3 Mandatory Secondary Sweeps
* **Label-Efficiency Curve:** Fine-tune `ByT5 Supervised`, `ssl_mlm`, `ssl_contrastive`, `jepa_mask_only`, and `jepa_cross_view` using stratified subsets of **10%, 25%, 50%, and 100%** of `Train` labels (5 seeds each).
* **Cross-Lingual Transfer Regimes:** Train on `ID-only`, `EN-only`, and `ID+EN` for `XLM-R (Raw/+Norm)`, `ByT5 Supervised`, and `Byte-JEPA`.
* **Sequence Budget Sensitivity:** Compare `L_max = 512` vs `L_max = 1024` bytes on `Byte-JEPA` (reporting deltas specifically on comments $>512$ bytes).

### 5.4 Gate 5 Checklist (Stop Until All Pass)
- [ ] All models trained across all 5 seeds with per-seed predictions saved to `outputs/preds/<model>_seed<S>.parquet`.
- [ ] Zero models touched `Test` or `Hard Negatives` during training or threshold calibration.

---

## Phase 6: Multi-Regime Evaluation, Latent Audits, Statistical Testing & Release

### 6.1 Evaluation Suite (`src/eval_suite.py`)

Compute mean $\pm$ std across all 5 seeds on six diagnostic suites:

1. **Natural Imbalanced Test (`ID`, `EN`, `Combined`):** Primary **MCC** and **PR-AUC**; secondary Macro-F1, Precision, Recall.
2. **Zero-Shot Cross-Lingual / Cross-Scam Transfer:** `Train ID → Test EN` and `Train EN → Test ID` (MCC & PR-AUC).
3. **Obfuscation Robustness Suite (Strictly Separated Single-Family LOOFO vs. Compound `mixed`):**
   To eliminate any partial family overlap between `Byte-JEPA` Cross-View pretraining and unseen LOOFO evaluation, report obfuscation robustness across **three explicitly separated sub-tables** (measuring **MCC**, **Attack Success Rate [ASR]**, and **Performance Drop Rate [PDR]** relative to clean test spam):
   * **Suite 3A — Controlled Synthetic LOOFO (*Pure Single-Family*, 0% Pretraining Overlap):** Clean test spam perturbed by a single held-out morphological/segmentation generator (`leetspeak` only, `spacing_symbol` only, `transposition` only).
   * **Suite 3B — In-the-Wild Single-Family Test Slice:** Natural test comments tagged with exactly one `obfuscation_family`, partitioned into **Seen Single-Family** (`homoglyph` only, `zero_width` only) vs. **Unseen Single-Family** (`leetspeak` only, `spacing_symbol` only).
   * **Suite 3C — In-the-Wild Compound Obfuscation (`mixed`):** Separate table dedicated exclusively to multi-family natural spam (`obfuscation_family == "mixed"`), accompanied by error breakdowns across `obfuscation_components` (e.g., `"homoglyph+leetspeak"`, `"leetspeak+zero_width"`).
4. **Bilingual Hard-Negative Suite:** Subgroup **False Positive Rate (FPR)** separately on `benign_unicode` (ID/EN) and `anti_judol` / `anti_scam` (ID/EN), alongside subword tokenizer diagnostics (**Subword Fertility** and **`[UNK]` Rate**).
5. **Latent Geometry Audit (Frozen Encoders):** Frozen Linear Probe MCC, **RankMe**, paired Clean-vs-Unseen-Obfuscated Cosine Similarity, **Alignment & Uniformity** [Wang & Isola, 2020], and 2D UMAP projection (clean vs. obfuscated spam vs. benign Unicode).
6. **Runtime Efficiency Profile:** Measure inference latency (ms/comment, p50 & p95) at `batch_size=1` and `batch_size=32` on both H100 GPU and CPU (verifying zero overhead vs. `ByT5-Encoder`).

### 6.2 Statistical Significance (`src/stats_tests.py`)
* **Paired McNemar's Test** on pooled/per-seed test predictions (`Byte-JEPA` vs. each baseline and vs. `Mask-Only`).
* **Almost Stochastic Order (ASO)** (`deep-significance`, $\alpha = 0.05$, $\tau_{\text{ASO}} < 0.2$ strong stochastic dominance) across the 5 random seeds for MCC, LOOFO MCC, and Hard-Negative FPR.

### 6.3 Compliant Public Release (`scripts/export_dehydrated.py`)
* Export `release/dehydrated_benchmark.csv` containing **strictly** `comment_id, video_id, lang, split, label, obfuscation_family, obfuscation_components, hard_neg_type`.
* Run automated compliance check verifying `text_raw`, `author_hash`, and all raw PII columns are absent before creating any public release tag.

### 6.4 Gate 6 Checklist (Paper-Ready Sign-Off)
- [ ] All LaTeX/Markdown result tables and SVG/PDF figures generated directly from logged prediction files (zero hardcoded numbers).
- [ ] Pure single-family LOOFO (Suites 3A & 3B) and compound `mixed` obfuscation (Suite 3C) are reported in separate tables without mixing.
- [ ] McNemar $p$-values and ASO $\epsilon_{\min}$ values attached to every main claim.
- [ ] `release/dehydrated_benchmark.csv` passes zero-`text_raw` compliance check.
- [ ] Paper limitations section documents exact empirical coverage at 1024 bytes, cross-scam shift between ID and EN, and dehydrated link-rot mitigation.
