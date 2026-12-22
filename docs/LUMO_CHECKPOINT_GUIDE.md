
* **VALIDATION:** Confirm file exists at `docs/LUMO_TRAINING_GUIDE.md`.
* **INTEGRATION:** Part 19 training & post-training operations guide.

---

### FILE: `docs/LUMO_CHECKPOINT_GUIDE.md`
* **ACTION:** ADD
* **PURPOSE:** Documents atomic tensor checkpointing (`safetensors` + `weights_only=True` training state + JSON RNG), SHA-256 verification, retention policy, interrupted-run recovery, inference-only export, and safe-loading security rules.
* **DEPENDENCIES:** `services/lumo-foundation/lumo_foundation/checkpointing/*`.
* **COMPLETE CODE:**

```markdown
# LUMO Pro — Tensor Checkpointing & Safe Loading Guide

- **Package Path:** `services/lumo-foundation/lumo_foundation/checkpointing/`
- **Artifact Root:** `artifacts/lumo-pro/` (Git-ignored via `artifacts/lumo-pro/.gitignore`)
- **Format Version:** `lumo-ckpt-v1`
- **Status:** **Implemented in source** — awaiting local test execution (`pytest services/lumo-foundation/tests/test_checkpoint.py`).

---

## 1. Checkpoint Bundle Layout (`step-XXXXXXXX/`)

Every LUMO Pro training checkpoint is written atomically via `.tmp-step-*` staging + `fsync` + `os.replace`:

| File | Format | Contents |
| :--- | :--- | :--- |
| `model.safetensors` | Safetensors (zero pickle) | Unique contiguous CPU weight tensors (`lm_head.weight` alias deduplicated when weight-tied and re-bound on load). |
| `model_config.json` | JSON | Exact `LumoProConfig` and architectural hyperparameters. |
| `training_state.pt` | PyTorch tensor archive | `optimizer_state_dict`, `scheduler_state_dict`, `global_step`, `epoch`, `best_val_loss`, `total_tokens_seen`, `sampler_state`. |
| `rng_state.json` | Pure JSON | Python, NumPy, PyTorch CPU, and CUDA RNG states for reproducible resume (no pickle). |
| `checkpoint_manifest.json` | JSON | Provenance metadata: Git commit, config hashes, tokenizer version/SHA-256, dataset manifest hash, parameter count. |
| `checksums.sha256.json` | JSON | Per-file SHA-256 checksums and deterministic `master_sha256`. |

---

## 2. Mandatory Safe Loading Rules

1. **Never load arbitrary untrusted pickle files.**
2. Always run `verify_checkpoint_directory()` before loading weights or resuming training.
3. Model weights load exclusively through `safetensors.torch.load_file`.
4. `training_state.pt` loads strictly after SHA-256 verification with `torch.load(..., weights_only=True)`.
5. Corrupt hashes, missing/extra tensor keys, parameter count mismatches, or `NaN`/`Inf` weights raise `CheckpointIntegrityError` immediately.

---

## 3. Pointers, Retention & Recovery

- **Atomic Pointers:** `latest.json` and `best.json` update atomically after each save, alongside `manifests/model_registry.json`.
- **Interrupted-Write Recovery:** Leftover `.tmp-*` staging directories are cleaned automatically without harming previously completed checkpoints.
- **Retention Policy:** Prunes older step directories beyond `max_keep_last` while permanently protecting both `latest` and `best`.

---

## 4. Verification & Inference Export CLI Commands

```bash
# Verify SHA-256 integrity, config match, and tensor finiteness
python3 -m lumo_foundation.scripts.verify_checkpoint \
  --checkpoint-root artifacts/lumo-pro/runs/smoke-001/checkpoints \
  --checkpoint latest \
  --require-training-state

# Export lightweight inference-only bundle (strips optimizer state, bundles verified tokenizer)
python3 -m lumo_foundation.scripts.export_model \
  --checkpoint best \
  --checkpoint-root artifacts/lumo-pro/runs/smoke-001/checkpoints \
  --tokenizer-dir artifacts/lumo-pro/tokenizer/v1 \
  --output-dir artifacts/lumo-pro/exports/lumo-pro-v1
