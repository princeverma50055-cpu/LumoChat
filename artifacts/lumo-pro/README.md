# LUMO Pro — Model Artifacts & Safe Checkpoint Policy

This directory stores locally generated **LUMO Pro** model checkpoints, inference exports, version manifests, and evaluation reports. **Generated weights and optimizer states are Git-ignored.**

## Directory Layout

- `artifacts/lumo-pro/checkpoints/` — Atomic training checkpoints (`step-XXXXXXXX/`), `latest.json`, and `best.json` pointers.
- `artifacts/lumo-pro/exports/` — Inference-only `safetensors` bundles (weights + `model_config.json` + checksums, no optimizer state).
- `artifacts/lumo-pro/manifests/` — Versioned model registry (`model_registry.json`) tracking checkpoint status and SHA-256 hashes.
- `artifacts/lumo-pro/reports/` — Training, preflight, and held-out evaluation reports.

## Checkpoint Bundle Structure (`step-XXXXXXXX/`)

1. `model.safetensors` — Real neural-network weight tensors (zero pickle).
2. `model_config.json` — Exact `LumoProConfig` required to reconstruct the architecture.
3. `training_state.pt` — Optimizer and scheduler state dicts (omitted in inference-only exports).
4. `rng_state.json` — Pure-JSON Python, NumPy, PyTorch CPU, and CUDA RNG states for reproducible resume.
5. `checkpoint_manifest.json` — Step, epoch, validation loss, tokenizer version/SHA-256, dataset manifest hash, training config, and Git commit.
6. `checksums.sha256.json` — Per-file SHA-256 hashes and deterministic `master_sha256`.

## Safe Loading Policy (Mandatory)

1. **Never load arbitrary untrusted pickle files.**
2. Always run `verify_checkpoint_directory()` before loading weights or training state.
3. Model weights MUST be loaded exclusively via `safetensors.torch.load_file`.
4. `training_state.pt` MUST only be loaded after its SHA-256 matches `checksums.sha256.json` AND with `torch.load(..., weights_only=True)`.
5. Any checkpoint failing checksum, key-schema, or finite-tensor checks is rejected with `CheckpointIntegrityError`.
