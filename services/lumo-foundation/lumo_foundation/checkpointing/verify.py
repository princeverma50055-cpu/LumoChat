"""SHA-256 integrity and tensor corruption verification for LUMO Pro checkpoints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as safetensors_load_file

from lumo_foundation.model.config import LumoProConfig

REQUIRED_BASE_FILES: tuple[str, ...] = (
    "model.safetensors",
    "model_config.json",
    "checkpoint_manifest.json",
    "checksums.sha256.json",
)


class CheckpointIntegrityError(RuntimeError):
    """Raised when a checkpoint is missing, tampered with, corrupted, or unsafe to load."""


@dataclass(frozen=True)
class CheckpointVerificationResult:
    valid: bool
    checkpoint_dir: str
    checkpoint_format_version: str
    checkpoint_type: str
    global_step: int
    epoch: int
    best_val_loss: float | None
    master_sha256: str
    verified_files_count: int
    tensor_count: int
    total_stored_parameters: int
    checked_finite_tensors: bool
    model_config_hash: str
    tokenizer_version: str | None
    tokenizer_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_master_sha256(file_hashes: dict[str, str]) -> str:
    canonical = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _safe_child_path(root: Path, filename: str) -> Path:
    if not filename or "/" in filename or "\\" in filename or filename in {".", ".."}:
        raise CheckpointIntegrityError(f"Unsafe tracked filename in checkpoint checksums: {filename!r}")
    candidate = (root / filename).resolve()
    if candidate.parent != root:
        raise CheckpointIntegrityError(f"Path traversal detected for tracked file: {filename!r}")
    return candidate


def verify_checkpoint_directory(
    checkpoint_dir: str | Path,
    check_tensor_finiteness: bool = True,
    require_training_state: bool = False,
) -> CheckpointVerificationResult:
    """Verify every file, SHA-256 hash, config schema, and tensor integrity in a checkpoint."""
    root = Path(checkpoint_dir).resolve()
    if not root.is_dir():
        raise CheckpointIntegrityError(f"Checkpoint directory does not exist: {root}")

    for filename in REQUIRED_BASE_FILES:
        if not (root / filename).is_file():
            raise CheckpointIntegrityError(f"Missing required checkpoint file: {root / filename}")

    try:
        checksum_doc = json.loads((root / "checksums.sha256.json").read_text(encoding="utf-8"))
        manifest = json.loads((root / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointIntegrityError(f"Corrupt checkpoint JSON metadata in {root}: {exc}") from exc

    tracked_files = checksum_doc.get("files")
    expected_master = checksum_doc.get("master_sha256")
    if not isinstance(tracked_files, dict) or not tracked_files or not isinstance(expected_master, str):
        raise CheckpointIntegrityError("checksums.sha256.json has invalid or empty structure.")

    for required in ("model.safetensors", "model_config.json", "checkpoint_manifest.json"):
        if required not in tracked_files:
            raise CheckpointIntegrityError(
                f"checksums.sha256.json does not cover mandatory file {required!r}."
            )

    if require_training_state and "training_state.pt" not in tracked_files:
        raise CheckpointIntegrityError(
            f"Checkpoint {root} does not contain training_state.pt required for training resume."
        )

    # 1. Verify per-file SHA-256 and recompute master SHA-256
    verified_hashes: dict[str, str] = {}
    for filename, expected_hash in tracked_files.items():
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise CheckpointIntegrityError(
                f"Malformed SHA-256 entry for {filename!r} in checksums.sha256.json."
            )
        target = _safe_child_path(root, filename)
        if not target.is_file():
            raise CheckpointIntegrityError(f"Tracked checkpoint file is missing: {target}")
        actual_hash = compute_file_sha256(target)
        if actual_hash != expected_hash:
            raise CheckpointIntegrityError(
                f"SHA-256 mismatch for {filename}: expected {expected_hash}, got {actual_hash}."
            )
        verified_hashes[filename] = actual_hash

    recomputed_master = compute_master_sha256(verified_hashes)
    if recomputed_master != expected_master:
        raise CheckpointIntegrityError(
            f"Master checkpoint SHA-256 mismatch: expected {expected_master}, got {recomputed_master}."
        )

    # 2. Validate model configuration schema and hash consistency
    try:
        model_cfg = LumoProConfig.load(root / "model_config.json")
    except Exception as exc:
        raise CheckpointIntegrityError(f"Invalid model_config.json in {root}: {exc}") from exc

    recorded_cfg_hash = manifest.get("model_config_hash")
    if recorded_cfg_hash and recorded_cfg_hash != model_cfg.config_hash():
        raise CheckpointIntegrityError(
            f"model_config_hash mismatch: manifest records {recorded_cfg_hash}, "
            f"actual model_config.json hashes to {model_cfg.config_hash()}."
        )

    # 3. Load and verify real safetensors weights (zero pickle)
    weights_path = root / "model.safetensors"
    try:
        tensors = safetensors_load_file(str(weights_path), device="cpu")
    except Exception as exc:
        raise CheckpointIntegrityError(f"Failed to read model.safetensors in {root}: {exc}") from exc

    if not tensors:
        raise CheckpointIntegrityError("model.safetensors contains zero tensors.")

    total_stored_params = 0
    for name, tensor in tensors.items():
        total_stored_params += int(tensor.numel())
        if check_tensor_finiteness and not bool(torch.isfinite(tensor).all().item()):
            raise CheckpointIntegrityError(
                f"Non-finite (NaN or Inf) values detected in weight tensor {name!r}."
            )

    expected_params = model_cfg.estimate_parameter_count()
    if total_stored_params != expected_params:
        raise CheckpointIntegrityError(
            f"Parameter count mismatch in model.safetensors: found {total_stored_params:,}, "
            f"expected {expected_params:,} from model_config.json."
        )

    return CheckpointVerificationResult(
        valid=True,
        checkpoint_dir=str(root),
        checkpoint_format_version=str(manifest.get("checkpoint_format_version", "unknown")),
        checkpoint_type=str(manifest.get("checkpoint_type", "training")),
        global_step=int(manifest.get("global_step", 0)),
        epoch=int(manifest.get("epoch", 0)),
        best_val_loss=(
            float(manifest["best_val_loss"]) if manifest.get("best_val_loss") is not None else None
        ),
        master_sha256=recomputed_master,
        verified_files_count=len(verified_hashes),
        tensor_count=len(tensors),
        total_stored_parameters=total_stored_params,
        checked_finite_tensors=check_tensor_finiteness,
        model_config_hash=model_cfg.config_hash(),
        tokenizer_version=manifest.get("tokenizer_version"),
        tokenizer_sha256=manifest.get("tokenizer_sha256"),
    )
