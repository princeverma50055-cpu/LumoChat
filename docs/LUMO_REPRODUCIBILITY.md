# LUMO Pro — Reproducibility Specification & Limits

- **Core Modules:** `training/reproducibility.py`, `checkpointing/manager.py`, `data/dataset.py`
- **Verification Test:** `services/lumo-foundation/tests/test_reproducibility.py`
- **Status:** **Implemented in source** — awaiting local test execution.

---

## 1. Deterministic Controls Implemented

Every LUMO Pro training and preparation run locks and records the full provenance chain:

1. **Global Seeding (`seed_everything`):** Seeds `PYTHONHASHSEED`, Python `random`, `numpy.random`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, and DataLoader workers (`dataloader_worker_init_fn`).
2. **Deterministic Dataset Splits (`data/dataset.py`):** Assigns every cleaned document to `train`, `validation`, or `test` using `SHA-256(seed:source_name:doc_hash)`, ensuring identical splits regardless of file ordering.
3. **Artifact Hash Chain:** Every `training_report.json` and `checkpoint_manifest.json` records:
   - `git_commit` and `git_dirty` status
   - `model_config_hash` (SHA-256 of canonical `LumoProConfig`)
   - `training_config_hash` (SHA-256 of canonical `TrainingConfig`)
   - `tokenizer_version` and `tokenizer_sha256` (master SHA-256 across all 6 tokenizer files)
   - `dataset_manifest_hash` (SHA-256 of `split_manifest.json`)
   - Exact Python, PyTorch, NumPy, and CUDA versions + hardware profile + UTC start/end timestamps
4. **Pure-JSON RNG Resume (`rng_state.json`):** Captures and restores Python, NumPy, PyTorch CPU, and CUDA RNG states cleanly without pickle deserialization.

---

## 2. Honest Limits to Exact Bit-for-Bit Reproducibility

Exact bit-for-bit identical floating-point weights are **guaranteed only when** running on the same CPU/GPU hardware, identical software versions, identical `num_workers`, and `--deterministic` mode. Reproducibility has well-known engineering limits across environments:

1. **Different GPU Architectures:** Tensor Core scheduling and fused SDPA kernels differ across Turing (T4), Ampere (A100/RTX 3090), Ada (L4/RTX 4090), and Hopper (H100).
2. **CUDA / cuDNN / PyTorch Upgrades:** Kernel implementations and floating-point reduction orders can change slightly across library releases.
3. **Mixed Precision (`BF16`/`FP16`):** Non-associative parallel reductions in atomic GPU ops introduce small numerical drift even with identical seeds.
4. **Different Batch / Accumulation Topologies:** Changing micro-batch size and gradient accumulation steps while keeping effective batch size constant can still cause tiny rounding differences in gradient summation.

When reproducing a run across different machines, compare **validation loss trajectories and held-out evaluation metrics** rather than expecting identical weight SHA-256 hashes.
