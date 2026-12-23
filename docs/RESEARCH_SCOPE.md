# Research Focus, Scope Lock & Boundaries — Byte-JEPA

**Working Title:** *Byte-JEPA: Normalizer-Free Detection of Unicode-Obfuscated Social Media Spam via Joint-Embedding Predictive Learning*  
**Target Venues:** Scopus Q1/Q2 (*Journal of Information Security and Applications*, *Natural Language Processing Journal*, *Machine Learning with Applications*, *ACM TALLIP*, *Neural Computing and Applications*, *Social Network Analysis and Mining*)  
**Compute Environment:** NVIDIA H100 (BF16 + SDPA/Flash Attention, dynamic batch padding, full multi-seed & SSL pretraining)  
**Status:** Scope Locked (Rev 3 — Bilingual ID/EN + Reviewer-Hardened + Governance Locked) — Option A1 (`Byte-JEPA` with `ByT5-Encoder` Backbone)

---

## 1. Problem Framing

This research addresses **open-vocabulary adversarial content moderation on noisy social media without rule-based text normalization**, evaluated on a **bilingual (`Indonesian` + `English`) in-the-wild YouTube spam testbed** covering both Indonesian illegal online gambling (IOG / *judol*) promotions and English Unicode-obfuscated crypto, giveaway, casino, and phishing scam bots.

Three core scientific gaps anchor this study:

1. **Failure of Rule-Based Normalizers & the Signal Destruction Paradox**  
   Standard *sanitize-then-classify* pipelines (NFKC/NFKD, regex stripping, UTS #39 confusable skeletons) fail to invert *lossy* adversarial transformations—including phonetic leetspeak, arbitrary punctuation/whitespace injection, character transposition, cross-script homoglyphs, and implicit semantic reframing [Boucher et al., 2022; Le et al., 2022; Pruthi et al., 2019; GLYPH, 2026]. Simultaneously, aggressive sanitization destroys discriminative behavioral evidence of adversarial intent embedded in raw byte anomalies.
2. **Structural Collapse of Fixed Subword Tokenizers**  
   Without normalization, closed-vocabulary subword Transformers (WordPiece/SentencePiece models such as XLM-RoBERTa and IndoBERTweet) suffer from *subword fertility* inflation and `[UNK]` collapse when exposed to non-Latin Unicode blocks, mathematical alphanumerics, and invisible zero-width/Bidi control characters [Rust et al., 2021; Petrov et al., 2023].
3. **The 99% F1 Illusion, Second-Order Shortcut Learning & Limitations of Existing SSL Objectives**  
   Random i.i.d. splits obscure three severe failure modes in raw-text spam modeling [Geirhos et al., 2020; McCoy et al., 2019; Dixon et al., 2018]:
   * **Non-ASCII / Script-Presence Shortcut:** Flagging benign organic comments with decorative Unicode fonts, kaomoji, heavy emojis, or non-Latin scripts as spam.
   * **Lexical Overlap Bias:** Flagging organic anti-gambling or anti-scam discourse (warnings/critiques mentioning *"slot"*, *"gacor"*, *"crypto"*, *"WhatsApp"*) as promotional spam.
   * **Mismatch of Standard SSL on Adversarial Raw Bytes:** Surface-level Masked Language Modeling (Byte-MLM) wastes model capacity reconstructing stochastic Unicode noise and invisible characters, while Contrastive Learning (InfoNCE/SimCSE) suffers from **false-negative collisions** due to high template repetition across spam batches.

---

## 2. Core Methodological Contribution: `Byte-JEPA`

Rather than stacking multiple supervised architectures, this study introduces **Joint-Embedding Predictive Learning directly in raw UTF-8 byte space** on top of a pretrained tokenizer-free multilingual backbone (`google/byt5-small`, encoder-only).

### Three Novelty Pillars

1. **Codepoint-Aligned Text-Space JEPA (Mask-Only & Cross-View)**  
   * **UTF-8 Codepoint-Aligned Span Masking:** Multibyte Unicode characters (homoglyphs, mathematical fonts, zero-width characters) span 2–4 bytes. Mask boundaries are strictly aligned to UTF-8 codepoint boundaries (preventing lead/continuation byte leakage), with elevated sampling probability over non-ASCII / high-entropy byte regions (*anomaly-aware span masking*).
   * **Asymmetric Target–Context Conditioning:** The **Target Encoder** ($f_{\bar{\theta}}$, updated via Exponential Moving Average, $\tau \approx 0.996$, stop-gradient) encodes the intact comment $x$ into contextualized block latents. Two controlled variants are evaluated:
     * **`Byte-JEPA (Mask-Only)`:** The online **Context Encoder** ($f_\theta$) receives only the codepoint-aligned span-masked raw comment (0% synthetic obfuscation) to establish pure latent-prediction robustness free of synthetic generator artifacts and isolate objective gains from training recipes.
     * **`Byte-JEPA (Cross-View)`:** The Context Encoder receives a **synthetically obfuscated (strictly disjoint from LOOFO test families) and target-span-masked view** $\tilde{x}_{\text{ctx}}$.
   * **Positional Latent Predictor ($g_\phi$):** A lightweight 2–4 layer Transformer predictor takes context representations plus positional learnable mask tokens to predict the missing **target latent blocks** in $f_{\bar{\theta}}$ space—forcing the encoder to discard surface byte noise and preserve pragmatic semantics.
2. **Preventing Dimensional Collapse Without Negative Pairs (`EMA + VICReg`)**  
   Because promotional spam comments exhibit heavy template duplication, in-batch contrastive objectives push semantically identical spam instances apart (*false-negative collision*). While an EMA Target Encoder prevents *complete collapse*, EMA alone does not prevent **dimensional collapse** on short, highly repetitive text. Combining EMA with **Variance–Covariance Regularization (VICReg)** [Bardes et al., 2022] enforces latent-space isotropy and full-rank utilization without negative pairs.
   * **Implementation Invariant:** VICReg variance and covariance terms are computed on **pre-L2-normalized** block latents (never after unit-sphere L2 normalization, where per-dimension variance is geometrically capped around $1/d$).
3. **Zero-Overhead Inference Deployment & 1024-Byte Extrapolation**  
   After SSL pretraining and supervised fine-tuning (Label-Smoothed Binary Focal Loss), the EMA Target Encoder and Latent Predictor are discarded completely. Inference executes a single `ByT5-Encoder` + linear classification head with zero added latency over standard ByT5, leveraging ByT5's **relative position bias** to process up to **1024 UTF-8 bytes** natively across languages.

---

## 3. Research Questions (RQs)

* **RQ1 (Zero-Shot Obfuscation & Cross-Lingual Robustness — LOOFO & Cross-Lingual Transfer):** Does latent-space predictive learning (`Byte-JEPA`, both *Mask-Only* and *Cross-View*) yield stronger *obfuscation-invariant* representations under structurally disjoint unseen obfuscation families (**LOOFO**) and **zero-shot cross-lingual / cross-scam transfer** (`Train ID → Test EN` and `Train EN → Test ID`) than subword Transformers (raw and NFKC/UTS #39 normalized), standalone Raw Byte-CNN, supervised ByT5, and alternative byte-level SSL objectives (Byte-MLM, Contrastive)?
* **RQ2 (Mitigation of Shortcut Learning):** Does latent predictive alignment in `Byte-JEPA` significantly reduce the False Positive Rate (FPR) on a bilingual counterfactual **Hard-Negative Suite** (benign styled-Unicode comments and organic anti-gambling/anti-scam discourse) compared to supervised and alternative SSL baselines?
* **RQ3 (Representation Quality, Label Efficiency & Mechanistic Ablations):** How well do *frozen* `Byte-JEPA` representations separate spam from hard negatives under linear probing and latent-geometry audits (clean-vs-obfuscated cosine similarity, Alignment/Uniformity, **Effective Rank / RankMe**), how large is the gain under low-label regimes (10%, 25%, 50%, 100% labels), and what is the isolated impact of (a) `EMA only` vs. `VICReg only` vs. `EMA + VICReg`, (b) `Mask-Only` vs. `Cross-View`, (c) codepoint-aligned masking, and (d) sequence cutoff (`512` vs. `1024` bytes)?

---

## 4. Controlled Experimental Matrix

### 4.1 Paradigm-Level SSL Comparison (Identical `ByT5-Encoder` Backbone & Bilingual Unlabeled Corpus)

| SSL Paradigm (`ByT5-Encoder`) | Pretraining Objective | Hypothesized Behavior |
| :--- | :--- | :--- |
| **`ByT5` Supervised Only** | None (direct fine-tuning) | Strong pretrained baseline; vulnerable to unseen obfuscation shifts. |
| **`ByT5` + Byte-MLM (Denoising)** | Surface UTF-8 byte reconstruction | Wastes capacity predicting stochastic Unicode / zero-width surface noise. |
| **`ByT5` + Contrastive (InfoNCE / SimCSE)** | Pull positive views, repel in-batch negatives | Suffers from *false-negative collisions* on repetitive spam templates. |
| **`Byte-JEPA (Mask-Only)`** | Pure span-masked block latent prediction (0% synthetic obfuscation) | Refutes synthetic-artifact overfitting and *objective-vs-recipe* confounding. |
| **`Byte-JEPA (Cross-View)` (Proposed)** | Cross-view block latent prediction (EMA + Predictor + VICReg) | Discards surface noise in latent space; highest LOOFO & cross-lingual robustness and lowest Hard-Negative FPR. |

### 4.2 Mechanistic & Anti-Collapse Ablations (RQ3)

| Ablation Axis | Controlled Variants | Diagnostic Proof |
| :--- | :--- | :--- |
| **Collapse Prevention** | `EMA only` vs. `VICReg only (no EMA)` vs. `EMA + VICReg` | Quantify dimensional collapse via **Effective Rank (RankMe)** on frozen block latents + LOOFO MCC. |
| **View Conditioning** | `Byte-JEPA (Mask-Only)` vs. `Byte-JEPA (Cross-View)` | Separate pure latent-masking gains from cross-view invariance gains. |
| **Mask Alignment** | Random byte span masking vs. UTF-8 codepoint-aligned anomaly-aware masking | Verify prevention of multibyte lead/continuation byte leakage. |
| **Sequence Budget** | `512 bytes` vs. `1024 bytes` (codepoint-safe Head 75% + Tail 25% truncation) | Measure sensitivity on emoji/math-font dense spam comments. |
| **Cross-Lingual Transfer** | `ID → ID`, `EN → EN`, `ID+EN → ID/EN`, **`ID → EN` (zero-shot)**, **`EN → ID` (zero-shot)** | Test whether `Byte-JEPA` captures language-agnostic obfuscation & scam semantics better than `XLM-R`. |

### 4.3 Orthogonal Obfuscation Family Disjointness Matrix (Anti-Overfitting Guard)

To guarantee that LOOFO evaluates genuine *zero-shot* generalization rather than overfitting to synthetic pretraining artifacts, pretraining cross-view augmentations and held-out LOOFO test families are separated by **orthogonal structural mechanisms**:

| Phase | Structural Mechanism Class | Specific Obfuscation Families |
| :--- | :--- | :--- |
| **Pretraining Cross-View ($\tilde{x}_{\text{ctx}}$)** | **Encoding & Visual-Script Noise** | Zero-Width / Bidi control injection, Mathematical Alphanumeric & decorative Unicode fonts, cross-script homoglyphs (Cyrillic/Greek). |
| **Held-Out LOOFO (Unseen Test)** | **Morphological & Segmentation Noise + In-the-Wild** | Phonetic leetspeak (`g4c0r`, `sl0t`, `wh4ts4pp`, `cr7pt0`), punctuation/whitespace segmentation (`g.a.c.o.r`, `T e l e g r a m`), character transposition/repetition (`gacoorr`), plus **natural in-the-wild obfuscations** never defined in any synthetic generator. |

### 4.4 Cross-Paradigm Baselines

* **Sparse / Classical:** TF-IDF Char N-Gram (3–5) + LinearSVC / LightGBM (latency & non-neural reference).
* **Multilingual Subword Transformer:** **`XLM-RoBERTa-base`** (Raw and +NFKC / UTS #39 control) — primary bilingual subword competitor across ID, EN, and zero-shot cross-lingual transfer.
* **Monolingual Subword Specialists (Per-Language Controls):** `IndoBERTweet` (ID, Raw & +NFKC/UTS #39) and `DeBERTa-v3-base` or `RoBERTa-base` (EN, Raw & +NFKC/UTS #39).
* **Local Byte-Level:** Raw UTF-8 Byte-CNN (standalone, demonstrating local-receptive-field vulnerability to non-ASCII shortcuts and anti-gambling/anti-scam lexical overlap).
* **Tokenizer-Free Supervised:** ByT5-Encoder (standalone, supervised), *(optional: CANINE-S)*.

---

## 5. Scope Lock (In-Scope vs. Out-of-Scope)

| Dimension | In-Scope | Out-of-Scope |
| :--- | :--- | :--- |
| **Platform, Languages & Domains** | Public YouTube comments in **Indonesian (`id`)** (IOG / *judol* spam) and **English (`en`)** (crypto, giveaway, casino, phishing scam bots) harvested via multi-wave stratified channel sampling (`ID` & `US` regions). | Other platforms (TikTok, Instagram, X, Telegram); non-ID/EN training corpora. |
| **Input Modality** | **Raw UTF-8 text (`text_raw`) only** as model encoder input. | Images/thumbnails/OCR (watermarked ads), audio/video features, external URL crawling, user-profile or social-graph features. |
| **Preprocessing & Sequence Budget** | **0% text normalization** for tokenizer-free models (raw UTF-8 bytes `0–255`). Primary max length **1024 bytes** via **dynamic batch padding / length bucketing** on H100, backed by a pre-training byte-length percentile audit (`p50/p90/p95/p99/max` by language & subgroup), **UTF-8 codepoint-safe Head 75% + Tail 25% truncation** on outliers, and a `512 vs. 1024` sensitivity check. NFKC / UTS #39 applied *strictly* as an experimental control on subword baselines. | Custom dictionary-based normalizers, stemming/lemmatization, stopword removal, mid-codepoint byte slicing, and synthetic oversampling (SMOTE) on discrete byte sequences. |
| **Backbone Strategy** | **Option A1 Locked:** `google/byt5-small` (encoder-only, relative position bias) as the shared backbone for `Byte-JEPA` and all SSL controls (100k+ bilingual unlabeled comments, 5–10 epochs BF16 on H100). | Training `Byte-JEPA` from random initialization (*from scratch*) or stacking dual-branch CNN+ByT5 inside the EMA loop. |
| **Harvesting, Labeling & Partition Lock** | Multi-wave raw harvesting with per-video ceiling caps (`FETCH_FULL_REPLIES = False`), global MinHash deduplication, **author-disjoint + temporal Partition Lock before mining**, 100% natural imbalanced human-verified Test Set + Hard-Negative Suite (audited via Cohen's $\kappa \ge 0.80$ per `docs/ANNOTATION_RUBRIC.md`). | Keyword-filtered crawling, artificially 50:50 balanced Test Sets, multi-class brand classification, or unverified auto-labels on Test/Hard Negatives. |
| **Evaluation Protocol** | **Group-Stratified + Temporal Holdout**, **Orthogonal LOOFO**, **Zero-Shot Cross-Lingual Transfer (`ID↔EN`)**, **Bilingual Hard-Negative Suite**, **Frozen Linear Probing**, **Latent Geometry & RankMe Audit**, **Label Efficiency Curves** (10%/25%/50%/100%), GPU/CPU latency profiling, and 5-seed paired testing (**McNemar's test** + **ASO**). | Live production deployment testing on YouTube servers or white-box gradient attacks against proprietary Google/YouTube moderation systems. |

---

## 6. Evaluation Metrics & Anti-Leakage Controls

* **Primary Classification Metrics:** Matthews Correlation Coefficient (**MCC**) and **PR-AUC** (with Macro-F1 as secondary), preventing accuracy inflation under natural imbalance [Chicco & Jurman, 2020; Saito & Rehmsmeier, 2015].
* **Adversarial & Shortcut Diagnostics:** Attack Success Rate (**ASR**), Performance Drop Rate (**PDR**), subgroup **FPR on Hard Negatives** (`benign_unicode`, `anti_judol`, `anti_scam`), byte-length percentile coverage (`p50/p90/p95/p99/max`), plus subword tokenizer diagnostics (**Subword Fertility** and **`[UNK]` Rate**).
* **Representation & Collapse Diagnostics:** Frozen linear probe MCC, **Effective Rank (RankMe)** [Garrido et al., 2023] on frozen block latents, paired clean-vs-unseen-obfuscated embedding cosine similarity, and Alignment & Uniformity [Wang & Isola, 2020].
* **Statistical Rigor:** 5 random seeds evaluated via paired **McNemar's test** and **Almost Stochastic Order (ASO)** [Dror et al., 2018, 2019; Ulmer et al., 2022].
* **Strict Anti-Leakage Rule:** Metadata columns (`comment_id`, `author_hash`, `video_id`, `category`, `lang`, `published_at`, `has_non_ascii`, `has_invisible_char`, `obfuscation_family`, `hard_neg_type`) are strictly excluded from model inputs and used solely for splitting, deduplication, and subgroup diagnostics.

---

## 7. Data Governance, Privacy & Reproducibility

See [`docs/DATA_GOVERNANCE_AND_HARVESTING.md`](DATA_GOVERNANCE_AND_HARVESTING.md) and [`docs/ANNOTATION_RUBRIC.md`](ANNOTATION_RUBRIC.md) for full operational protocols:

* **Authorized Collection & Zero-PII:** Collected exclusively via the official **YouTube Data API v3** (`textFormat="plainText"`, zero scraping), with one-way HMAC-SHA256 `author_hash` pseudonymization at ingestion.
* **Regulatory & Release Policy:** Conducted under **UU PDP No. 27/2022, Art. 15(1)** (scientific research exception) and YouTube API's 30-day refresh/retention boundary. Public release consists of **open-source code, orthogonal LOOFO generators, annotation rubrics, and Dehydrated ID-only dataset splits** (zero `text_raw`), optionally paired with a secondary open-license spam benchmark to ensure full reproducibility against YouTube comment deletion (*link rot*).

---

## 8. Threats to Validity & Explicit Limitations

1. **Multibyte Sequence Cutoff (1024-Byte Budget):** Raising the budget to 1024 UTF-8 bytes with codepoint-safe Head+Tail truncation covers extreme emoji/mathematical-font spam (~256+ 4-byte characters), though adversarial payloads buried strictly in the discarded middle of comments exceeding 1024 bytes may be truncated; coverage is reported empirically via byte-length percentiles.
2. **Synthetic View Augmentation vs. Real-World Obfuscation:** Overfitting to synthetic pretraining views in `Byte-JEPA (Cross-View)` is explicitly controlled via (a) the 0%-synthetic **`Byte-JEPA (Mask-Only)`** ablation and (b) orthogonal mechanism disjointness between pretraining augmentations and LOOFO test families, including natural in-the-wild subsets.
3. **Cross-Domain Scam Shift Between ID and EN:** Indonesian YouTube spam is heavily IOG-dominated whereas English YouTube spam spans crypto/giveaway/phishing bots; cross-lingual transfer (`ID↔EN`) therefore jointly stress-tests both language transfer and scam-subtype shift, which is analyzed explicitly in error breakdowns.
4. **YouTube Comment Link Rot in Dehydrated Releases:** Because moderation systems delete spam comments over time, ID-only rehydration yields partial future recall; deterministic reproducibility is safeguarded via open-source code, released orthogonal LOOFO suites, and optional secondary open-license evaluation.

---

## 9. Core Reference Anchors

See [`docs/SOTA_GAP_AUDIT.md`](SOTA_GAP_AUDIT.md) for the complete 2015–December 2026 audit and 214 verified citations. Core anchors include:

* **JEPA, Collapse Diagnostics & Non-Contrastive SSL:** LeCun (2022); Assran et al. (CVPR 2023 — I-JEPA); Bardes et al. (ICLR 2022 — VICReg; TMLR 2024 — V-JEPA); Garrido et al. (ICML 2023 — RankMe); Mo & Tong (NeurIPS 2024 — C-JEPA); Littwin et al. (NeurIPS 2024); Van Assel et al. (NeurIPS 2025); Huang et al. (ICLR 2026 — LLM-JEPA); Dinh & Vo (2026 — JEPA Paradox).
* **Adversarial Unicode & Evasion:** Boucher et al. (IEEE S&P 2022); Eger et al. (NAACL 2019); Le et al. (Findings of ACL 2022 — ANTHRO); Pajola & Conti (IEEE EuroS&P 2021); GLYPH (2026); UTS #39.
* **Tokenizer Failure & Byte-Level Models:** Rust et al. (ACL 2021); Petrov et al. (NeurIPS 2023); Xue et al. (TACL 2022 — ByT5); Clark et al. (TACL 2022 — CANINE); Kallini et al. (ICLR 2025 — MrT5); Pagnoni et al. (ACL 2025 — BLT).
* **Imbalance, Shortcut Mitigation & Evaluation Rigor:** Lin et al. (IEEE TPAMI 2020 — Focal Loss); Geirhos et al. (Nature Machine Intelligence 2020); Dixon et al. (AIES 2018); Röttger et al. (ACL 2021 — HateCheck); Chicco & Jurman (BMC Genomics 2020); Saito & Rehmsmeier (PLOS ONE 2015); Dror et al. (ACL 2018, 2019); Ulmer et al. (ICLR 2022 Workshop).
