# LUMO Dataset Curation, Deduplication & Governance Policy

**Reference Implementation:** `services/ai-research/training/dataset_cleaner.py`, `dataset_deduplicator.py`

## 1. Multi-Stage Quality Filtering (Gopher & FineWeb Standards)
Every pretraining and SFT document must pass five deterministic gates before tokenization:
1. **Unicode & Boilerplate Normalization**: NFKC normalization and HTML/script tag stripping.
2. **Minimum Substantive Length**: Documents with fewer than 8 words are discarded.
3. **Alphabetic Token Ratio**: At least $55\%$ of tokens must contain alphabetic characters.
4. **Symbol-to-Word Ceiling**: Hash/ellipsis/replacement-character ratio must remain below $0.35$.
5. **N-Gram Repetition Filter**: Top 3-gram word repetition fraction must not exceed $30\%$.

## 2. Three-Tier Deduplication Pipeline
- **Tier 1 (Exact Document Match)**: Normalized SHA-256 digest deduplication.
- **Tier 2 (Line-Level Boilerplate)**: MD5 paragraph/header deduplication across multi-line documents.
- **Tier 3 (Fuzzy Near-Duplicate MinHash LSH)**: 64-permutation universal MinHash signatures partitioned into $b=16$ bands $\times r=4$ rows over 5-gram word shingles, pruning pairs with Jaccard similarity $\ge 0.80$.

## 3. Zero-PII & Copyright Compliance
All ingested corpora are scanned through `PIIDetectorEngine` to redact API keys, credentials, emails, phone numbers, Aadhaar, and PAN identifiers prior to packing.
