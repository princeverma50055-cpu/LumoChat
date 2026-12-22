# LUMO Pro — Dataset Storage & Governance

This directory holds local dataset artifacts for training and evaluating **LUMO Pro**.
**Large raw corpora, processed text dumps, and tokenized binaries MUST NEVER be committed to Git.**

## Directory Layout

- `data/manifests/` — Versioned dataset source manifests (`sources.json` / `sources.yaml`), split manifests, and mixture configs (safe to track in Git when free of secrets/PII).
- `data/raw/` — Approved raw input files (`.jsonl`, `.json`, `.txt`, `.csv`, `.parquet`). **Git-ignored.**
- `data/processed/` — Cleaned, PII-redacted, deduplicated, and split JSONL records (`train.jsonl`, `validation.jsonl`, `test.jsonl`). **Git-ignored.**
- `data/tokenized/` — Memory-mapped `uint32` binary token shards (`*.bin`) and shard metadata (`*.meta.json`). **Git-ignored.**
- `data/evaluation/` — Held-out evaluation corpora used by `ContaminationGuard` to block train/test leakage and by Phase 7 evaluation scripts. **Git-ignored** unless explicitly approved small public test fixtures.

## Mandatory Dataset Provenance Policy

Every dataset entry registered in `data/manifests/` MUST declare:

1. `source_name` — Unique identifier for the dataset source.
2. `origin` — Canonical source URL or local origin identifier.
3. `license` — Explicit license identifier (e.g., `CC-BY-4.0`, `MIT`, `Apache-2.0`, `Public-Domain`). Records with `unknown` or empty licenses are rejected automatically.
4. `permission_status` — Must be `approved` or `explicit_review_approved` (with `reviewer` recorded).
5. `language` — Primary language (`english`, `hindi`, `hinglish`, `multilingual`, `code`).
6. `category` — One of the 12 dataset partitions (`general_knowledge`, `educational`, `mathematics`, `science`, `programming`, `software_engineering`, `hindi`, `english`, `hinglish`, `reasoning`, `technical_docs`, `conversation`).
7. `collection_date` — ISO-8601 date (`YYYY-MM-DD`).

## CLI Workflow

1. Validate source manifests and permissions:
   ```bash
   python3 -m lumo_foundation.scripts.validate_dataset --manifest data/manifests/sources.json
