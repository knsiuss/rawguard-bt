# Research Focus, Scope Lock & Boundaries — Byte-JEPA

**Working Title:** *Byte-JEPA: Normalizer-Free Detection of Unicode-Obfuscated Social Media Spam via Joint-Embedding Predictive Learning*  
**Target Venues:** Scopus Q1/Q2 (*Journal of Information Security and Applications*, *Natural Language Processing Journal*, *Machine Learning with Applications*, *ACM TALLIP*, *Neural Computing and Applications*, *Social Network Analysis and Mining*)  
**Compute Environment:** NVIDIA H100 (BF16 + SDPA/Flash Attention, dynamic batch padding, full multi-seed & SSL pretraining)  
**Status:** Scope Locked (Rev 2 — Reviewer-Hardened) — Option A1 (`Byte-JEPA` with `ByT5-Encoder` Backbone)

---

## 1. Problem Framing

This research frames illegal online gambling (IOG) promotional spam in Indonesian YouTube comments not as a localized moderation task, but as an **extreme real-world adversarial testbed** for a global challenge: **open-vocabulary adversarial content moderation on low-resource, noisy social media without rule-based text normalization**.

Three core scientific gaps anchor this study:

1. **Failure of Rule-Based Normalizers & the Signal Destruction Paradox**  
   Standard *sanitize-then-classify* pipelines (NFKC/NFKD, regex stripping, UTS #39 confusable skeletons) fail to invert *lossy* adversarial transformations—including local phonetic leetspeak, arbitrary punctuation/whitespace injection, character transposition, cross-script homoglyphs, and implicit semantic reframing [Boucher et al., 2022; Le et al., 2022; Pruthi et al., 2019]. Simultaneously, aggressive sanitization destroys discriminative behavioral evidence of adversarial intent embedded in raw byte anomalies.
2. **Structural Collapse of Fixed Subword Tokenizers**  
   Without normalization, closed-vocabulary subword Transformers (WordPiece/SentencePiece models such as IndoBERTweet and XLM-R) suffer from *subword fertility* inflation and `[UNK]` collapse when exposed to non-Latin Unicode blocks, mathematical alphanumerics, and invisible zero-width/Bidi control characters [Rust et al., 2021; Petrov et al., 2023].
3. **The 99% F1 Illusion, Second-Order Shortcut Learning & Limitations of Existing SSL Objectives**  
   Random i.i.d. splits obscure three severe failure modes in raw-text spam modeling [Geirhos et al., 2020; McCoy et al., 2019; Dixon et al., 2018]:
   * **Non-ASCII / Script-Presence Shortcut:** Flagging benign organic comments with decorative Unicode fonts, kaomoji, heavy emojis, or non-Latin scripts as spam.
   * **Lexical Overlap Bias:** Flagging organic anti-gambling discourse (warnings/critiques mentioning *"slot"*, *"gacor"*, *"maxwin"*) as promotional spam.
   * **Mismatch of Standard SSL on Adversarial Raw Bytes:** Surface-level Masked Language Modeling (Byte-MLM) wastes model capacity reconstructing stochastic Unicode noise and invisible characters, while Contrastive Learning (InfoNCE/SimCSE) suffers from **false-negative collisions** due to high template repetition across spam batches.

---

## 2. Core Methodological Contribution: `Byte-JEPA`

Rather than combining multiple supervised architectures, this study introduces **Joint-Embedding Predictive Learning directly in raw UTF-8 byte space** on top of a pretrained tokenizer-free backbone (`google/byt5-small`, encoder-only).

### Three Novelty Pillars

1. **Codepoint-Aligned Text-Space JEPA (Mask-Only & Cross-View)**  
   * **UTF-8 Codepoint-Aligned Span Masking:** Multibyte Unicode characters (homoglyphs, mathematical fonts, zero-width characters) span 2–4 bytes. Mask boundaries are strictly aligned to UTF-8 codepoint boundaries (preventing lead/continuation byte leakage), with elevated sampling probability over non-ASCII / high-entropy byte regions (*anomaly-aware span masking*).
   * **Asymmetric Target–Context Conditioning:** The **Target Encoder** ($f_{\bar{\theta}}$, updated via Exponential Moving Average, $\tau \approx 0.996$, stop-gradient) encodes the intact comment $x$ into contextualized block latents. Two controlled variants are evaluated:
     * **`Byte-JEPA (Mask-Only)`:** The online **Context Encoder** ($f_\theta$) receives only the codepoint-aligned span-masked raw comment (0% synthetic obfuscation) to establish pure latent-prediction robustness free of synthetic generator artifacts.
     * **`Byte-JEPA (Cross-View)`:** The Context Encoder receives a **synthetically obfuscated (strictly disjoint from LOOFO test families) and target-span-masked view** $\tilde{x}_{\text{ctx}}$.
   * **Positional Latent Predictor ($g_\phi$):** A lightweight 2–4 layer Transformer predictor takes context representations plus positional learnable mask tokens to predict the missing **target latent blocks** in $f_{\bar{\theta}}$ space—forcing the encoder to discard surface byte noise and preserve pragmatic semantics.
2. **Preventing Dimensional Collapse Without Negative Pairs (`EMA + VICReg`)**  
   Because promotional spam comments exhibit heavy template duplication, in-batch contrastive objectives push semantically identical spam instances apart (*false-negative collision*). While an EMA Target Encoder prevents *complete collapse* (all embeddings collapsing to a single constant vector), EMA alone does not prevent **dimensional collapse** (embeddings concentrating in a low-dimensional subspace) on short, highly repetitive text. Combining EMA with **Variance–Covariance Regularization (VICReg)** [Bardes et al., 2022] enforces latent-space isotropy and full-rank utilization without negative pairs.
   * **Implementation Invariant:** VICReg variance and covariance terms are computed on **pre-L2-normalized** block latents (never after unit-sphere L2 normalization, where per-dimension variance is geometrically capped around $1/d$).
3. **Zero-Overhead Inference Deployment & 1024-Byte Extrapolation**  
   After SSL pretraining and supervised fine-tuning (Label-Smoothed Binary Focal Loss), the EMA Target Encoder and Latent Predictor are discarded completely. Inference executes a single `ByT5-Encoder` + linear classification head with zero added latency over standard ByT5, leveraging ByT5's **relative position bias** to process up to **1024 UTF-8 bytes** natively.

---

## 3. Research Questions (RQs)

* **RQ1 (Zero-Shot Obfuscation Robustness — LOOFO):** Does latent-space predictive learning (`Byte-JEPA`, both *Mask-Only* and *Cross-View*) yield stronger *obfuscation-invariant* representations under structurally disjoint unseen obfuscation families (*Leave-One-Obfuscation-Family-Out*) than subword Transformers (raw and NFKC/UTS #39 normalized), standalone Raw Byte-CNN, supervised ByT5, and alternative byte-level SSL objectives (Byte-MLM, Contrastive)?
* **RQ2 (Mitigation of Shortcut Learning):** Does latent predictive alignment in `Byte-JEPA` significantly reduce the False Positive Rate (FPR) on a counterfactual **Hard-Negative Suite** (benign styled-Unicode comments and organic anti-gambling discourse) compared to supervised and alternative SSL baselines?
* **RQ3 (Representation Quality, Label Efficiency & Mechanistic Ablations):** How well do *frozen* `Byte-JEPA` representations separate spam from hard negatives under linear probing and latent-geometry audits (clean-vs-obfuscated cosine similarity, Alignment/Uniformity, **Effective Rank / RankMe**), how large is the gain under low-label regimes (10%, 25%, 50%, 100% labels), and what is the isolated impact of (a) `EMA only` vs. `VICReg only` vs. `EMA + VICReg`, (b) `Mask-Only` vs. `Cross-View`, (c) codepoint-aligned masking, and (d) sequence cutoff (`512` vs. `1024` bytes)?

---

## 4. Controlled Experimental Matrix

### 4.1 Paradigm-Level SSL Comparison (Identical `ByT5-Encoder` Backbone & Unlabeled Corpus)

| SSL Paradigm (`ByT5-Encoder`) | Pretraining Objective | Hypothesized Behavior |
| :--- | :--- | :--- |
| **`ByT5` Supervised Only** | None (direct fine-tuning) | Strong pretrained baseline; vulnerable to unseen obfuscation shifts. |
| **`ByT5` + Byte-MLM (Denoising)** | Surface UTF-8 byte reconstruction | Wastes capacity predicting stochastic Unicode / zero-width surface noise. |
| **`ByT5` + Contrastive (InfoNCE / SimCSE)** | Pull positive views, repel in-batch negatives | Suffers from *false-negative collisions* on repetitive spam templates. |
| **`Byte-JEPA (Mask-Only)`** | Pure span-masked block latent prediction (0% synthetic obfuscation) | Refutes synthetic-artifact overfitting; isolates pure latent prediction gain. |
| **`Byte-JEPA (Cross-View)` (Proposed)** | Cross-view block latent prediction (EMA + Predictor + VICReg) | Discards surface noise in latent space; highest LOOFO robustness and lowest Hard-Negative FPR. |

### 4.2 Mechanistic & Anti-Collapse Ablations (RQ3)

| Ablation Axis | Controlled Variants | Diagnostic Proof |
| :--- | :--- | :--- |
| **Collapse Prevention** | `EMA only` vs. `VICReg only (no EMA)` vs. `EMA + VICReg` | Quantify dimensional collapse via **Effective Rank (RankMe)** on frozen block latents + LOOFO MCC. |
| **View Conditioning** | `Byte-JEPA (Mask-Only)` vs. `Byte-JEPA (Cross-View)` | Separate pure latent-masking gains from cross-view invariance gains. |
| **Mask Alignment** | Random byte span masking vs. UTF-8 codepoint-aligned anomaly-aware masking | Verify prevention of multibyte lead/continuation byte leakage. |
| **Sequence Budget** | `512 bytes` vs. `1024 bytes` (codepoint-safe Head 75% + Tail 25% truncation) | Measure sensitivity on emoji/math-font dense spam comments. |

### 4.3 Orthogonal Obfuscation Family Disjointness Matrix (Anti-Overfitting Guard)

To guarantee that LOOFO evaluates genuine *zero-shot* generalization rather than overfitting to synthetic pretraining artifacts, pretraining cross-view augmentations and held-out LOOFO test families are separated by **orthogonal structural mechanisms**:

| Phase | Structural Mechanism Class | Specific Obfuscation Families |
| :--- | :--- | :--- |
| **Pretraining Cross-View ($\tilde{x}_{\text{ctx}}$)** | **Encoding & Visual-Script Noise** | Zero-Width / Bidi control injection, Mathematical Alphanumeric & decorative Unicode fonts, cross-script homoglyphs (Cyrillic/Greek). |
| **Held-Out LOOFO (Unseen Test)** | **Morphological & Segmentation Noise + In-the-Wild** | Local phonetic leetspeak (`g4c0r`, `sl0t`, `m4xw1n`), punctuation/whitespace segmentation (`g.a.c.o.r`, `s l o t`), character transposition/repetition (`gacoorr`), plus **natural in-the-wild obfuscations** never defined in any synthetic generator. |

### 4.4 Cross-Paradigm Baselines

* **Sparse / Classical:** TF-IDF Char N-Gram (3–5) + LinearSVC / LightGBM (latency & non-neural reference).
* **Subword Transformers:** IndoBERTweet (Raw) and IndoBERTweet (+NFKC / UTS #39 control).
* **Local Byte-Level:** Raw UTF-8 Byte-CNN (standalone, demonstrating local-receptive-field vulnerability to non-ASCII shortcuts and anti-gambling lexical overlap).
* **Tokenizer-Free Supervised:** ByT5-Encoder (standalone, supervised), *(optional: CANINE-S)*.

---

## 5. Scope Lock (In-Scope vs. Out-of-Scope)

| Dimension | In-Scope | Out-of-Scope |
| :--- | :--- | :--- |
| **Platform & Language** | Public Indonesian YouTube comments (informal slang & code-mixing) across 5 channel categories: Gaming, News, Podcast/Entertainment, Sports, Education. | Other platforms (TikTok, Instagram, X, Telegram); non-Indonesian primary training corpora. |
| **Input Modality** | **Raw UTF-8 text (`text_raw`) only** as model encoder input. | Images/thumbnails/OCR (watermarked ads), audio/video features, external URL crawling, user-profile or social-graph features. |
| **Preprocessing & Sequence Budget** | **0% text normalization** for tokenizer-free models (raw UTF-8 bytes `0–255`). Primary max length **1024 bytes** via **dynamic batch padding / length bucketing** on H100, backed by a pre-training byte-length percentile audit (`p50/p90/p95/p99/max` by subgroup), **UTF-8 codepoint-safe Head 75% + Tail 25% truncation** on outliers, and a `512 vs. 1024` sensitivity check. NFKC / UTS #39 applied *strictly* as an experimental control on subword baselines. | Custom dictionary-based normalizers, stemming/lemmatization, stopword removal, mid-codepoint byte slicing, and synthetic oversampling (SMOTE) on discrete byte sequences. |
| **Backbone Strategy** | **Option A1 Locked:** `google/byt5-small` (encoder-only, relative position bias) as the shared backbone for `Byte-JEPA` and all SSL controls (50k–100k unlabeled comments, 5–10 epochs BF16 on H100). | Training `Byte-JEPA` from random initialization (*from scratch*) or stacking dual-branch CNN+ByT5 inside the EMA loop (avoids confounding two novelty claims). |
| **Task & Labeling** | Binary classification (`1` = explicit/implicit gambling promotion, `0` = non-promotion including anti-gambling & benign Unicode) under natural class imbalance (~8%–15% spam). Label reliability audited via stratified subset (300–500 samples) using Cohen's $\kappa$. | Multi-class brand/game classification; full dual-annotation of 100% of the raw training corpus. |
| **Evaluation Protocol** | MinHash deduplication, **Group-Stratified Split** (`author_hash`), **Temporal Holdout** (`published_at`), **Orthogonal LOOFO**, **Hard-Negative Suite**, **Frozen Linear Probing**, **Latent Geometry & RankMe Audit** (effective rank, cosine similarity, alignment/uniformity, UMAP), **Label Efficiency Curves** (10%/25%/50%/100%), GPU/CPU latency profiling, and 5-seed paired testing (**McNemar's test** + **ASO**). | Live production deployment testing on YouTube servers or white-box gradient attacks against proprietary Google/YouTube moderation systems. |

---

## 6. Evaluation Metrics & Anti-Leakage Controls

* **Primary Classification Metrics:** Matthews Correlation Coefficient (**MCC**) and **PR-AUC** (with Macro-F1 as secondary), preventing accuracy inflation under natural imbalance [Chicco & Jurman, 2020; Saito & Rehmsmeier, 2015].
* **Adversarial & Shortcut Diagnostics:** Attack Success Rate (**ASR**), Performance Drop Rate (**PDR**), subgroup **FPR on Hard Negatives** (`benign_unicode` and `anti_judol`), byte-length percentile coverage (`p50/p90/p95/p99/max`), plus subword tokenizer diagnostics (**Subword Fertility** and **`[UNK]` Rate**).
* **Representation & Collapse Diagnostics:** Frozen linear probe MCC, **Effective Rank (RankMe)** [Garrido et al., 2023] on frozen block latents, paired clean-vs-unseen-obfuscated embedding cosine similarity, and Alignment & Uniformity [Wang & Isola, 2020].
* **Statistical Rigor:** 5 random seeds evaluated via paired **McNemar's test** and **Almost Stochastic Order (ASO)** [Dror et al., 2018, 2019; Ulmer et al., 2022].
* **Strict Anti-Leakage Rule:** Metadata columns (`comment_id`, `author_hash`, `video_id`, `category`, `published_at`, `has_non_ascii`, `has_invisible_char`) are strictly excluded from model inputs and used solely for splitting, deduplication, and subgroup diagnostics.

---

## 7. Data Governance, Privacy & Ethics

* **Authorized Collection:** Collected exclusively via the official **YouTube Data API v3** (`textFormat="plainText"`, zero web scraping), adhering to *YouTube API Services Developer Policies*.
* **Zero-PII Pseudonymization:** Display names, profile URLs, and raw channel IDs are never stored. `authorChannelId` is hashed at ingestion via one-way HMAC-SHA256 (`author_hash`) strictly for author-disjoint splitting.
* **Regulatory & Release Policy:** Conducted under the scientific research exception of Indonesia's Personal Data Protection Law (**UU PDP No. 27/2022, Art. 15(1)**), observing YouTube API's 30-day data refresh/retention boundary. Source code, evaluation scripts, synthetic LOOFO generators, and annotation rubrics will be released openly; raw comment dumps are excluded from public repositories and restricted to gated academic verification.

---

## 8. Threats to Validity & Explicit Limitations

1. **Multibyte Sequence Cutoff (1024-Byte Budget):** Although raising the budget to 1024 UTF-8 bytes with codepoint-safe Head+Tail truncation covers extreme emoji/mathematical-font spam (~256+ 4-byte characters), adversarial payloads buried strictly in the discarded middle of excessively long comments (>1024 bytes) could still be missed; coverage is reported empirically via byte-length percentile tables.
2. **Synthetic View Augmentation vs. Real-World Obfuscation:** Controlled synthetic obfuscators generate cross-view training pairs for `Byte-JEPA (Cross-View)`. Overfitting risk is mitigated via both (a) the 0%-synthetic **`Byte-JEPA (Mask-Only)`** control and (b) strict orthogonal mechanism disjointness between pretraining augmentations and LOOFO test families, including natural in-the-wild obfuscation subsets.
3. **Cross-Platform Generalization:** While UTF-8 byte modeling is language-agnostic, short repetitive YouTube comment structures differ from long-form forums or encrypted messaging streams.
4. **Subset Inter-Annotator Audit:** Cohen's $\kappa$ is evaluated on a stratified audit subset (test set and hard negatives) rather than 100% of the training corpus.

---

## 9. Core Reference Anchors

* **JEPA, Collapse Diagnostics & Non-Contrastive SSL:** LeCun (OpenReview 2022 — Autonomous Machine Intelligence); Assran et al. (CVPR 2023 — I-JEPA); Bardes et al. (ICLR 2022 — VICReg); Garrido et al. (ICML 2023 — RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank); Bardes et al. (2024 — V-JEPA); Wang & Isola (ICML 2020 — Alignment & Uniformity).
* **Adversarial Unicode & Evasion:** Boucher et al. (IEEE S&P 2022); Eger et al. (NAACL 2019); Le et al. (Findings of ACL 2022); Pajola & Conti (IEEE EuroS&P 2021); UTS #39.
* **Tokenizer Failure & Byte-Level Models:** Rust et al. (ACL 2021); Petrov et al. (NeurIPS 2023); Xue et al. (TACL 2022 — ByT5); Clark et al. (TACL 2022 — CANINE); Zhang et al. (NeurIPS 2015); Kim et al. (AAAI 2016); Kallini et al. (ICLR 2025 — MrT5); Pagnoni et al. (ACL 2025 — BLT).
* **Imbalance, Shortcut Mitigation & Evaluation Rigor:** Lin et al. (IEEE TPAMI 2020 — Focal Loss); Geirhos et al. (Nature Machine Intelligence 2020); Dixon et al. (AIES 2018); Kaushik et al. (ICLR 2020); Gardner et al. (Findings of EMNLP 2020); Röttger et al. (ACL 2021 — HateCheck); Chicco & Jurman (BMC Genomics 2020); Saito & Rehmsmeier (PLOS ONE 2015); Dror et al. (ACL 2018, 2019); Ulmer et al. (ICLR 2022 Workshop).
