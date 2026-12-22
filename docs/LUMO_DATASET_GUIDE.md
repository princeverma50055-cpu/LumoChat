
* **VALIDATION:** Confirm file exists at `docs/LUMO_TOKENIZER_GUIDE.md`.
* **INTEGRATION:** Part 19 tokenizer documentation.

---

### FILE: `docs/LUMO_DATASET_GUIDE.md`
* **ACTION:** ADD
* **PURPOSE:** Documents the A–Z dataset engineering pipeline: legal provenance enforcement, streaming multi-format ingestion, code-safe cleaning & PII redaction, quality filtering, exact + MinHash LSH near-deduplication, eval contamination guard, deterministic splits, and memory-mapped `uint32` token shards.
* **DEPENDENCIES:** `services/lumo-foundation/lumo_foundation/data/*`, `data/README.md`.
* **COMPLETE CODE:**

```markdown
# LUMO Pro — Dataset Engineering & Governance Guide

- **Package Path:** `services/lumo-foundation/lumo_foundation/data/`
- **Storage Layout:** `data/{manifests,raw,processed,tokenized,evaluation}/` (raw, processed, and binary shards are Git-ignored via `data/.gitignore`).
- **Status:** **Pipeline implemented in source** — **Requires user-supplied, legally approved datasets** for real model training.

---

## 1. Mandatory Provenance & License Policy

Every raw dataset source registered in `data/manifests/sources.json` (or `.yaml`) MUST specify:
`source_name`, `origin`, `license`, `permission_status`, `language`, `category`, `collection_date`, and `file_path`.

- Sources with `license` in `{unknown, unverified, proprietary, all-rights-reserved, ""}` are **rejected automatically** (`DatasetPolicyError`).
- `permission_status` must be `approved` or `explicit_review_approved` (requiring a recorded `reviewer`).
- Supported streaming formats: `.jsonl`, `.json`, `.txt`, `.csv`, and `.parquet` (optional `pyarrow`).

### Supported Dataset Partitions (12 Categories)

`general_knowledge`, `educational`, `mathematics`, `science`, `programming`, `software_engineering`, `hindi`, `english`, `hinglish`, `reasoning`, `technical_docs`, `conversation`.

---

## 2. Processing Stages

1. **Streaming Ingestion (`ingest.py`):** Streams records line/batch-by-batch with strict UTF-8 decoding and corrupt-record counting so multi-gigabyte corpora do not require loading into RAM.
2. **Cleaning & PII Redaction (`clean.py`):**
   - Filters corrupt replacement/control bytes and empty/oversized records.
   - Applies NFC Unicode normalization, HTML/boilerplate removal for prose, and indentation-preserving whitespace normalization for code categories.
   - Redacts API keys, emails, phone numbers, PAN, Aadhaar-like numbers, Luhn-valid credit cards, and IPv4 addresses (`[REDACTED_*]`).
   - Runs lightweight deterministic language detection (`english`, `hindi`, `hinglish`, `indic_other`, `code`).
3. **Category-Aware Quality Filter (`quality_filter.py`):** Drops degenerate repetition and garbled noise while lowering alphanumeric-ratio thresholds for `programming`, `software_engineering`, `mathematics`, `science`, and `technical_docs`.
4. **Deduplication & Contamination Guard (`deduplicate.py`):**
   - Normalized SHA-256 exact deduplication.
   - Pure-Python 64-permutation MinHash + LSH banding near-duplicate filtering.
   - Held-out evaluation n-gram contamination blocking (`--eval-files`).
5. **Deterministic Splits & Memory-Mapped Shards (`dataset.py`):**
   - Assigns each document deterministically to `train`, `validation`, or `test` using `SHA-256(seed:source:doc_hash)`.
   - Streams `uint32` token IDs separated by `<|doc_sep|>` directly into `train.bin`, `validation.bin`, and `test.bin` with `*.meta.json` and `split_manifest.json`.
   - `LumoMemmapTokenDataset` reads windows on demand via `numpy.memmap` and emits `document_ids` for cross-document attention isolation.

---

## 3. CLI Workflow

```bash
# 1. Validate source licenses, permissions, and file syntax
python3 -m lumo_foundation.scripts.validate_dataset \
  --manifest data/manifests/sources.json

# 2. Clean, deduplicate, split, and tokenize into memory-mapped shards
python3 -m lumo_foundation.scripts.prepare_dataset \
  --manifest data/manifests/sources.json \
  --tokenizer-dir artifacts/lumo-pro/tokenizer/v1 \
  --processed-dir data/processed \
  --tokenized-dir data/tokenized \
  --eval-files data/evaluation/held_out.jsonl
