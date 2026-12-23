# RawGuard-BT

**Normalizer-Free Detection of Unicode-Obfuscated Social Media Spam Using Byte-Level CNN and ByT5**

## Overview

Rule-based text normalizers (NFKC, confusable mappings, regex sanitizers) fail against lossy character transformations and destroy adversarial intent signals in raw text, while static subword tokenizers (`WordPiece`, `SentencePiece`) suffer from subword fertility inflation and `[UNK]` collapse under Unicode obfuscation.

`RawGuard-BT` operates directly on raw UTF-8 byte sequences (`0–255`) without text normalization:

- **Local Surface Branch (`RawByteEncoder`)**: Multi-scale + dilated 1D Byte-CNN (`k = 3, 5, 7, 9` and dilated `k = 5, d = 2`) with masked attention pooling to capture leetspeak, zero-width injections, and multibyte Unicode anomalies.
- **Global Semantic Branch (`ByT5-Encoder`)**: Tokenizer-free Transformer encoder (`google/byt5-small`, encoder-only) with masked mean pooling to capture pragmatic context and distinguish spam promotion from organic anti-gambling discourse.
- **Adaptive Gated Fusion**: Dimension-wise gating with modality dropout (`p = 0.15`) to dynamically weight surface byte signals against semantic representations per comment.
- **Loss Objective**: Label-smoothed Binary Focal Loss (`gamma = 2.0`, `eps = 0.05`) tailored for naturally imbalanced comment streams.

## Repository Structure

```text
rawguard-bt/
├── scripts/
│   ├── discover_videos.py          # Stratified Indonesian YouTube video sampling
│   └── fetch_youtube_comments.py   # Zero-PII UTF-8 raw comment collector (YouTube Data API v3)
├── src/
│   └── models/
│       └── rawguard_bt.py          # RawByteEncoder, RawGuardBT, SmoothedBinaryFocalLoss
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Quickstart

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure environment variables:
   ```bash
   cp .env.example .env
   ```

3. Discover stratified target videos and collect raw UTF-8 comments:
   ```bash
   python scripts/discover_videos.py
   python scripts/fetch_youtube_comments.py
   ```

## Data Governance & Ethics

- Only `text_raw` is passed to model encoders; author identifiers are pseudonymized via one-way HMAC-SHA256 (`author_hash`) strictly for group-stratified splitting without storing PII.
- Raw comment dumps (`data/*.jsonl`) and `.env` are excluded from version control in compliance with YouTube API Services Developer Policies and UU PDP No. 27/2022.
