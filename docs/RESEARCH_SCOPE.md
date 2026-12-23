# Research Focus, Scope Lock & Boundaries

**Working Title:** *Normalizer-Free Detection of Unicode-Obfuscated Social Media Spam Using Byte-Level CNN and ByT5*  
**Target Venues:** Scopus Q1/Q2 (*Journal of Information Security and Applications*, *ACM TALLIP*, *Neural Computing and Applications*, *Social Network Analysis and Mining*, *Neural Processing Letters*)  
**Status:** Scope Locked — Pre-Collection & Pre-Experiment

---

## 1. Problem Framing

This study frames illegal online gambling (IOG) promotional spam in Indonesian YouTube comments not as a localized case study, but as an **extreme real-world adversarial testbed** for a global challenge: **open-vocabulary adversarial content moderation on low-resource, noisy social media without rule-based text normalization**.

Three core scientific gaps anchor this research:

1. **Failure of Rule-Based Normalizers & the Signal Destruction Paradox**  
   Standard *sanitize-then-classify* pipelines (NFKC/NFKD, regex stripping, UTS #39 confusable skeletons) fail to invert *lossy* adversarial transformations (phonetic local leetspeak, arbitrary punctuation/whitespace injection, character transposition, cross-script homoglyphs, and implicit semantic reframing) [Boucher et al., 2022; Le et al., 2022; Pruthi et al., 2019]. At the same time, aggressive stripping destroys discriminative evidence of adversarial intent embedded in raw byte anomalies.
2. **Structural Collapse of Fixed Subword Tokenizers**  
   Without normalization, closed-vocabulary subword Transformers (WordPiece/SentencePiece models such as IndoBERTweet and XLM-R) suffer from *subword fertility* inflation and `[UNK]` collapse when exposed to non-Latin Unicode blocks, mathematical alphanumerics, and invisible zero-width/Bidi control characters [Rust et al., 2021; Petrov et al., 2023].
3. **The 99% F1 Illusion & Second-Order Shortcut Learning**  
   Random i.i.d. splits and artificially balanced corpora obscure two critical failure modes in raw-text spam classifiers [Geirhos et al., 2020; McCoy et al., 2019; Dixon et al., 2018]:
   * **Non-ASCII / Script-Presence Shortcut:** Flagging benign organic comments that use decorative Unicode fonts, kaomoji, heavy emojis, or non-Latin scripts as spam.
   * **Lexical Overlap Bias:** Flagging organic anti-gambling discourse (e.g., warnings or critiques mentioning *"slot"*, *"gacor"*, *"maxwin"*) as promotional spam due to shared surface keywords.

---

## 2. Research Questions (RQs)

* **RQ1 (Zero-Shot Obfuscation Robustness — LOOFO):** To what extent does a normalizer-free hybrid architecture (`RawGuard-BT`: Raw UTF-8 Byte-CNN + ByT5-Encoder with Adaptive Gated Fusion) outperform subword Transformers (both raw and NFKC/UTS #39 normalized) under unseen obfuscation families (*Leave-One-Obfuscation-Family-Out*)?
* **RQ2 (Shortcut Learning Audit):** Does adaptive fusion of local byte anomalies and global pragmatic context significantly reduce the False Positive Rate (FPR) on a counterfactual **Hard-Negative Suite** (benign styled-Unicode comments and organic anti-gambling discourse) compared to standalone Byte-CNN and baseline classifiers?
* **RQ3 (Operational Efficiency & Interpretability):** What is the Pareto trade-off between adversarial robustness and inference latency (ms/comment) across sparse, byte-level, subword, and hybrid models, and how does the scalar fusion gate weight ($\bar{g}$) shift systematically across clean comments, heavily obfuscated spam, and hard negatives?

---

## 3. Scope Lock (In-Scope vs. Out-of-Scope)

| Dimension | In-Scope | Out-of-Scope |
| :--- | :--- | :--- |
| **Platform & Language** | Public Indonesian YouTube comments (informal slang & local code-mixing) across 5 channel categories: Gaming, News, Podcast/Entertainment, Sports, Education. | Other platforms (TikTok, Instagram, X, Telegram); non-Indonesian primary training corpora. |
| **Input Modality** | **Raw UTF-8 text (`text_raw`) only** as model encoder input. | Images/thumbnails/OCR (watermarked ads), audio/video features, external URL crawling, user-profile or social-graph features. |
| **Preprocessing** | **0% text normalization** for tokenizer-free models (direct UTF-8 bytes `0–255`, max length **512 bytes**). NFKC / UTS #39 applied *strictly* as an experimental control on subword baselines. | Custom dictionary-based normalizers, stemming/lemmatization, stopword removal, and synthetic oversampling (SMOTE) on discrete byte sequences. |
| **Models & Baselines** | **Proposed:** `RawGuard-BT` (Multi-Scale + Dilated Raw Byte-CNN + ByT5-Encoder-Only + Modality Dropout + Adaptive Gated Fusion + Label-Smoothed Binary Focal Loss).<br>**Core Baselines:** TF-IDF Char N-Gram (LinearSVC/LightGBM), Raw Byte-CNN (standalone), IndoBERTweet (Raw), IndoBERTweet (+NFKC/UTS #39), ByT5-Encoder (standalone), *(optional: CANINE-S)*. | Pixel-rendered models (PIXEL/MPIXEL), generative LLMs >1B parameters, or pretraining Transformer encoders from scratch. |
| **JEPA Extension** | **Optional Tier-2 Extension:** Obfuscation-Invariant Auxiliary Byte-JEPA (2–3 epochs on unlabeled YouTube comments) executed *only after* core supervised benchmarks are validated. | Training Byte-JEPA from scratch without a ByT5 backbone, or allowing JEPA tuning to block core experimental deliverables. |
| **Task & Labeling** | Binary classification (`1` = explicit/implicit gambling promotion, `0` = non-promotion including anti-gambling & benign Unicode) under natural class imbalance. Reliability audited via stratified subset (300–500 samples) using Cohen's $\kappa$. | Multi-class brand/game classification; full dual-annotation of 100% of the raw training corpus. |
| **Evaluation Protocol** | MinHash deduplication, **Group-Stratified Split** (`author_hash`), **Temporal Holdout** (`published_at`), **LOOFO**, **Hard-Negative Suite**, GPU/CPU latency profiling, and paired statistical testing (McNemar's test + multi-seed / ASO). | Live production deployment testing on YouTube servers or white-box gradient attacks against proprietary Google/YouTube moderation systems. |

---

## 4. Evaluation Metrics & Experimental Controls

* **Primary Classification Metrics:** Matthews Correlation Coefficient (**MCC**) and **PR-AUC** (with Macro-F1 as secondary), avoiding accuracy inflation under natural class imbalance (~8%–15% spam) [Chicco & Jurman, 2020; Saito & Rehmsmeier, 2015].
* **Adversarial & Shortcut Diagnostics:** Attack Success Rate (**ASR**), Performance Drop Rate (**PDR**), subgroup **FPR on Hard Negatives**, plus subword tokenizer diagnostics (**Subword Fertility** and **`[UNK]` Rate**).
* **Interpretability Metric:** Per-sample mean fusion gate activation ($\bar{g} \in [0, 1]$) logged across clean, obfuscated, and hard-negative subsets.
* **Statistical Rigor:** Multi-seed training (3–5 seeds) evaluated with paired **McNemar's test** and **Almost Stochastic Order (ASO)** [Dror et al., 2018; Ulmer et al., 2022].
* **Anti-Leakage Rule:** Metadata columns (`comment_id`, `author_hash`, `video_id`, `category`, `published_at`, diagnostic Unicode flags) are strictly excluded from model inputs and used solely for splitting, deduplication, and subgroup error analysis.

---

## 5. Data Governance, Privacy & Ethics

* **Authorized Collection:** Data is collected exclusively via the official **YouTube Data API v3** (`textFormat="plainText"`, no web scraping), adhering to *YouTube API Services Developer Policies*.
* **Zero-PII Pseudonymization:** Display names, profile URLs, and raw channel IDs are never persisted. `authorChannelId` is pseudonymized at ingestion via one-way HMAC-SHA256 (`author_hash`) solely to enforce author-disjoint splits.
* **Regulatory & Release Policy:** Conducted under the scientific research exception of Indonesia's Personal Data Protection Law (**UU PDP No. 27/2022, Art. 15(1)**), alongside awareness of the 30-day API data refresh/retention boundary. Source code, evaluation scripts, and annotation rubrics will be released openly; raw comment corpora are excluded from public repositories and restricted to sanitized/gated academic verification.

---

## 6. Threats to Validity & Explicit Limitations

1. **512-Byte Truncation Bound:** Multibyte UTF-8 characters (3–4 bytes per code point) consume sequence budget faster than ASCII, meaning unusually long comments placing promotional payloads at the tail may be truncated.
2. **Synthetic Injection in LOOFO:** Rare obfuscation families with insufficient natural frequency in the wild require controlled synthetic injection to ensure statistically valid zero-shot LOOFO evaluation.
3. **Cross-Platform Generalization:** Although raw UTF-8 modeling is language-agnostic, short repetitive YouTube comment dynamics differ structurally from long-form forums or encrypted messaging channels.
4. **Subset Inter-Annotator Audit:** Cohen's $\kappa$ measures agreement on a stratified audit subset (test set and hard negatives) rather than across the entire training set.

---

## 7. Core Reference Anchors

* **Adversarial Unicode & Evasion:** Boucher et al. (IEEE S&P 2022); Eger et al. (NAACL 2019); Le et al. (Findings of ACL 2022); Pajola & Conti (IEEE EuroS&P 2021); UTS #39.
* **Tokenizer Failure & Byte-Level Models:** Rust et al. (ACL 2021); Petrov et al. (NeurIPS 2023); Xue et al. (TACL 2022 — ByT5); Clark et al. (TACL 2022 — CANINE); Zhang et al. (NeurIPS 2015); Kim et al. (AAAI 2016).
* **Gated Fusion, Imbalance & Shortcut Mitigation:** Arevalo et al. (NCA 2020 — GMU); Yang et al. (ICLR 2017); Lin et al. (IEEE TPAMI 2020 — Focal Loss); Geirhos et al. (Nature Machine Intelligence 2020); Dixon et al. (AIES 2018); Röttger et al. (ACL 2021 — HateCheck).
* **Evaluation Rigor:** Chicco & Jurman (BMC Genomics 2020); Saito & Rehmsmeier (PLOS ONE 2015); Dror et al. (ACL 2018, 2019); Ulmer et al. (ICLR 2022 Workshop).
