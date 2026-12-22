"""Atomic tensor checkpoint manager, safe resume, retention policy, and model registry."""

from __future__ import annotations

import json
import os
import random
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from lumo_foundation.checkpointing.verify import (
    CheckpointIntegrityError,
    compute_file_sha256,
    compute_master_sha256,
    verify_checkpoint_directory,
)
from lumo_foundation.model.config import LumoProConfig
from lumo_foundation.model.model import LumoProForCausalLM
from lumo_foundation.training.reproducibility import get_git_revision

CHECKPOINT_FORMAT_VERSION = "lumo-ckpt-v1"


def _atomic_write_json(path: Path, payload: Any) -> Path:
    """Write JSON atomically via temp file + fsync + os.replace on the same filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex[:8]}"
    data = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _serialize_python_rng(state: tuple[Any, ...]) -> dict[str, Any]:
    version, internal_state, gauss_next = state
    return {
        "version": int(version),
        "internal_state": list(internal_state),
        "gauss_next": gauss_next,
    }


def _deserialize_python_rng(data: dict[str, Any]) -> tuple[Any, ...]:
    return (int(data["version"]), tuple(int(x) for x in data["internal_state"]), data["gauss_next"])


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states in pure JSON (no pickle)."""
    np_state = np.random.get_state()
    cpu_bytes = torch.get_rng_state().to(torch.uint8).cpu().tolist()
    cuda_states: list[list[int]] = []
    if torch.cuda.is_available():
        for st in torch.cuda.get_rng_state_all():
            cuda_states.append(st.to(torch.uint8).cpu().tolist())

    return {
        "python": _serialize_python_rng(random.getstate()),
        "numpy": {
            "bit_generator": str(np_state[0]),
            "keys": np_state[1].tolist(),
            "pos": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
        "torch_cpu": cpu_bytes,
        "torch_cuda": cuda_states,
    }


def restore_rng_state(payload: dict[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and matching CUDA RNG states safely."""
    if "python" in payload:
        random.setstate(_deserialize_python_rng(payload["python"]))
    if "numpy" in payload:
        np_info = payload["numpy"]
        np.random.set_state(
            (
                str(np_info["bit_generator"]),
                np.array(np_info["keys"], dtype=np.uint32),
                int(np_info["pos"]),
                int(np_info["has_gauss"]),
                float(np_info["cached_gaussian"]),
            )
        )
    if "torch_cpu" in payload:
        torch.set_rng_state(torch.tensor(payload["torch_cpu"], dtype=torch.uint8))
    if "torch_cuda" in payload and torch.cuda.is_available():
        saved_cuda = payload["torch_cuda"]
        if len(saved_cuda) == torch.cuda.device_count():
            tensors = [torch.tensor(b, dtype=torch.uint8) for b in saved_cuda]
            torch.cuda.set_rng_state_all(tensors)


def _extract_unique_state_dict(model: LumoProForCausalLM) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Return CPU contiguous tensors excluding tied weight aliases so safetensors stays clean."""
    raw = model.state_dict()
    excluded: list[str] = []
    out: dict[str, torch.Tensor] = {}
    for key, tensor in raw.items():
        if model.config.tie_word_embeddings and key == "lm_head.weight":
            excluded.append(key)
            continue
        out[key] = tensor.detach().to("cpu").contiguous()
    return out, excluded


def _load_weights_into_model(
    model: LumoProForCausalLM,
    weights_path: Path,
    map_location: str | torch.device = "cpu",
) -> None:
    """Load safetensors weights strictly and re-bind tied embeddings."""
    tensors = safetensors_load_file(str(weights_path), device="cpu")
    incompatible = model.load_state_dict(tensors, strict=False)

    allowed_missing = {"lm_head.weight"} if model.config.tie_word_embeddings else set()
    unexpected = set(incompatible.unexpected_keys)
    missing = set(incompatible.missing_keys) - allowed_missing

    if unexpected or missing:
        raise CheckpointIntegrityError(
            f"State dict key mismatch loading {weights_path}: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}."
        )

    if model.config.tie_word_embeddings:
        model.tie_weights()
        if model.lm_head.weight.data_ptr() != model.embed_tokens.weight.data_ptr():
            raise CheckpointIntegrityError("Failed to re-tie lm_head.weight after checkpoint load.")

    model.to(map_location)


def _move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: str | torch.device) -> None:
    target = torch.device(device)
    for state in optimizer.state.values():
        if isinstance(state, dict):
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(target)


class LumoCheckpointManager:
    """Production checkpoint manager for LUMO Pro pretraining, SFT, and inference exports."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        max_keep_last: int = 3,
        registry_path: str | Path | None = None,
    ) -> None:
        if max_keep_last < 1:
            raise ValueError(f"max_keep_last must be >= 1, got {max_keep_last}.")
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_keep_last = max_keep_last
        self.latest_pointer_path = self.checkpoint_dir / "latest.json"
        self.best_pointer_path = self.checkpoint_dir / "best.json"
        self.registry_path = (
            Path(registry_path).resolve()
            if registry_path is not None
            else (self.checkpoint_dir.parent / "manifests" / "model_registry.json").resolve()
        )
        self.recover_interrupted_writes()

    def recover_interrupted_writes(self) -> list[str]:
        """Remove any leftover `.tmp-*` staging directories left by crashed runs."""
        cleaned: list[str] = []
        for entry in self.checkpoint_dir.iterdir():
            if entry.is_dir() and entry.name.startswith(".tmp-"):
                shutil.rmtree(entry, ignore_errors=True)
                cleaned.append(entry.name)
        return cleaned

    def _read_pointer(self, pointer_path: Path) -> str | None:
        if not pointer_path.is_file():
            return None
        try:
            doc = json.loads(pointer_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        name = doc.get("checkpoint_name")
        if not isinstance(name, str) or "/" in name or "\\" in name or ".." in name:
            return None
        return name

    def resolve_checkpoint_path(self, target: str | Path) -> Path:
        """Resolve 'latest', 'best', step folder name, or explicit checkpoint path safely."""
        target_str = str(target).strip()
        if target_str == "latest":
            name = self._read_pointer(self.latest_pointer_path)
            if not name:
                raise CheckpointIntegrityError(
                    f"No 'latest' checkpoint recorded in {self.checkpoint_dir}."
                )
            resolved = (self.checkpoint_dir / name).resolve()
            if resolved.parent != self.checkpoint_dir:
                raise CheckpointIntegrityError("Invalid latest checkpoint pointer.")
            return resolved

        if target_str == "best":
            name = self._read_pointer(self.best_pointer_path)
            if not name:
                raise CheckpointIntegrityError(
                    f"No 'best' checkpoint recorded in {self.checkpoint_dir}."
                )
            resolved = (self.checkpoint_dir / name).resolve()
            if resolved.parent != self.checkpoint_dir:
                raise CheckpointIntegrityError("Invalid best checkpoint pointer.")
            return resolved

        direct = Path(target_str)
        if direct.is_dir():
            return direct.resolve()

        candidate = (self.checkpoint_dir / target_str).resolve()
        if candidate.is_dir() and candidate.parent == self.checkpoint_dir:
            return candidate

        raise CheckpointIntegrityError(f"Checkpoint target not found: {target!r}")

    def _update_registry(
        self,
        checkpoint_name: str,
        checkpoint_path: Path,
        manifest: dict[str, Any],
        master_sha256: str,
        is_best: bool,
    ) -> None:
        existing: dict[str, Any] = {
            "model_id": manifest.get("model_id", "lumo-pro"),
            "updated_at_utc": "",
            "latest_checkpoint": None,
            "best_checkpoint": None,
            "versions": [],
        }
        if self.registry_path.is_file():
            try:
                loaded = json.loads(self.registry_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("versions"), list):
                    existing = loaded
            except (OSError, json.JSONDecodeError):
                pass

        record = {
            "checkpoint_name": checkpoint_name,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_type": manifest.get("checkpoint_type", "training"),
            "global_step": manifest.get("global_step", 0),
            "epoch": manifest.get("epoch", 0),
            "best_val_loss": manifest.get("best_val_loss"),
            "master_sha256": master_sha256,
            "tokenizer_version": manifest.get("tokenizer_version"),
            "tokenizer_sha256": manifest.get("tokenizer_sha256"),
            "dataset_manifest_hash": manifest.get("dataset_manifest_hash"),
            "git_commit": manifest.get("git_commit"),
            "saved_at_utc": manifest.get("saved_at_utc"),
        }

        versions = [v for v in existing["versions"] if v.get("checkpoint_name") != checkpoint_name]
        versions.append(record)
        versions.sort(key=lambda v: int(v.get("global_step", 0)))

        existing["updated_at_utc"] = manifest.get("saved_at_utc")
        existing["latest_checkpoint"] = checkpoint_name
        if is_best or existing.get("best_checkpoint") is None:
            existing["best_checkpoint"] = checkpoint_name
        existing["versions"] = versions
        _atomic_write_json(self.registry_path, existing)

    def _apply_retention_policy(self) -> list[str]:
        """Keep the newest `max_keep_last` checkpoints plus protected `best` and `latest`."""
        protected: set[str] = set()
        for ptr in (self.latest_pointer_path, self.best_pointer_path):
            name = self._read_pointer(ptr)
            if name:
                protected.add(name)

        step_dirs = sorted(
            [
                d
                for d in self.checkpoint_dir.iterdir()
                if d.is_dir() and d.name.startswith("step-") and not d.name.startswith(".tmp-")
            ],
            key=lambda p: p.name,
        )

        keep_recent = {d.name for d in step_dirs[-self.max_keep_last :]}
        keep_set = protected | keep_recent
        pruned: list[str] = []
        for d in step_dirs:
            if d.name not in keep_set:
                shutil.rmtree(d, ignore_errors=True)
                pruned.append(d.name)
        return pruned

    def save_checkpoint(
        self,
        model: LumoProForCausalLM,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        global_step: int,
        epoch: int,
        best_val_loss: float | None,
        is_best: bool,
        metadata: dict[str, Any],
        sampler_state: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically persist real safetensors weights, training state, RNG, and SHA-256 hashes."""
        self.recover_interrupted_writes()
        ckpt_name = f"step-{global_step:08d}"
        final_dir = self.checkpoint_dir / ckpt_name
        staging_dir = self.checkpoint_dir / f".tmp-{ckpt_name}-{uuid.uuid4().hex[:8]}"
        staging_dir.mkdir(parents=True, exist_ok=False)

        try:
            # 1. Save real model tensor weights in safetensors format
            unique_tensors, excluded_tied = _extract_unique_state_dict(model)
            weights_path = staging_dir / "model.safetensors"
            safetensors_save_file(unique_tensors, str(weights_path))

            # 2. Save validated model_config.json
            model_cfg_path = model.config.save(staging_dir / "model_config.json")

            # 3. Save pure-JSON RNG state (zero pickle)
            rng_path = _atomic_write_json(staging_dir / "rng_state.json", capture_rng_state())

            # 4. Save optimizer + scheduler + scalar progress (loads with weights_only=True)
            training_state_path = staging_dir / "training_state.pt"
            training_state_payload = {
                "global_step": int(global_step),
                "epoch": int(epoch),
                "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
                "total_tokens_seen": int(metadata.get("total_tokens_seen", 0)),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "sampler_state": sampler_state or {},
            }
            torch.save(training_state_payload, str(training_state_path))

            # 5. Write checkpoint_manifest.json
            git_commit, git_dirty = get_git_revision()
            saved_at = datetime.now(timezone.utc).isoformat()
            manifest_payload: dict[str, Any] = {
                "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
                "checkpoint_type": "training",
                "model_id": model.config.model_id,
                "architecture_version": model.config.architecture_version,
                "model_config_hash": model.config.config_hash(),
                "global_step": int(global_step),
                "epoch": int(epoch),
                "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
                "total_tokens_seen": int(metadata.get("total_tokens_seen", 0)),
                "excluded_tied_keys": excluded_tied,
                "parameter_count": model.config.estimate_parameter_count(),
                "tokenizer_version": metadata.get("tokenizer_version"),
                "tokenizer_sha256": metadata.get("tokenizer_sha256"),
                "dataset_manifest_hash": metadata.get("dataset_manifest_hash"),
                "training_config_hash": metadata.get("training_config_hash"),
                "training_config": metadata.get("training_config"),
                "git_commit": git_commit,
                "git_dirty": git_dirty,
                "saved_at_utc": saved_at,
            }
            manifest_path = _atomic_write_json(staging_dir / "checkpoint_manifest.json", manifest_payload)

            # 6. Compute per-file & master SHA-256 checksums
            tracked = [weights_path, model_cfg_path, rng_path, training_state_path, manifest_path]
            file_hashes = {f.name: compute_file_sha256(f) for f in tracked}
            master_sha256 = compute_master_sha256(file_hashes)
            _atomic_write_json(
                staging_dir / "checksums.sha256.json",
                {
                    "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
                    "master_sha256": master_sha256,
                    "files": file_hashes,
                },
            )

            # 7. Atomic swap into final checkpoint directory
            backup_dir: Path | None = None
            if final_dir.exists():
                backup_dir = self.checkpoint_dir / f".tmp-old-{ckpt_name}-{uuid.uuid4().hex[:8]}"
                os.replace(final_dir, backup_dir)
            try:
                os.replace(staging_dir, final_dir)
            except Exception:
                if backup_dir is not None and backup_dir.exists() and not final_dir.exists():
                    os.replace(backup_dir, final_dir)
                raise
            finally:
                if backup_dir is not None and backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        # 8. Atomically update latest, best, and model_registry pointers
        pointer_doc = {
            "checkpoint_name": ckpt_name,
            "global_step": int(global_step),
            "epoch": int(epoch),
            "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
            "master_sha256": master_sha256,
            "updated_at_utc": saved_at,
        }
        _atomic_write_json(self.latest_pointer_path, pointer_doc)
        if is_best or not self.best_pointer_path.is_file():
            _atomic_write_json(self.best_pointer_path, pointer_doc)

        self._update_registry(
            checkpoint_name=ckpt_name,
            checkpoint_path=final_dir,
            manifest=manifest_payload,
            master_sha256=master_sha256,
            is_best=is_best,
        )
        self._apply_retention_policy()
        return final_dir

    def load_checkpoint(
        self,
        target: str | Path,
        model: LumoProForCausalLM,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        map_location: str | torch.device = "cpu",
        restore_rng: bool = True,
        verify_integrity: bool = True,
    ) -> dict[str, Any]:
        """Verify and restore model weights plus optional optimizer, scheduler, and RNG state."""
        ckpt_dir = self.resolve_checkpoint_path(target)
        need_train_state = optimizer is not None or scheduler is not None

        if verify_integrity:
            verify_checkpoint_directory(
                ckpt_dir,
                check_tensor_finiteness=True,
                require_training_state=need_train_state,
            )

        manifest = json.loads((ckpt_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
        saved_cfg = LumoProConfig.load(ckpt_dir / "model_config.json")
        if saved_cfg.config_hash() != model.config.config_hash():
            raise CheckpointIntegrityError(
                "Model architecture config mismatch between checkpoint and target model instance."
            )

        _load_weights_into_model(model, ckpt_dir / "model.safetensors", map_location=map_location)

        restored_info: dict[str, Any] = {
            "checkpoint_dir": str(ckpt_dir),
            "global_step": int(manifest.get("global_step", 0)),
            "epoch": int(manifest.get("epoch", 0)),
            "best_val_loss": manifest.get("best_val_loss"),
            "total_tokens_seen": int(manifest.get("total_tokens_seen", 0)),
            "manifest": manifest,
        }

        train_state_path = ckpt_dir / "training_state.pt"
        if need_train_state:
            if not train_state_path.is_file():
                raise CheckpointIntegrityError(f"Missing training_state.pt in {ckpt_dir}.")
            # Always load with weights_only=True after SHA-256 verification
            state_obj = torch.load(str(train_state_path), map_location="cpu", weights_only=True)
            if optimizer is not None and "optimizer_state_dict" in state_obj:
                optimizer.load_state_dict(state_obj["optimizer_state_dict"])
                _move_optimizer_state_to_device(optimizer, map_location)
            if scheduler is not None and "scheduler_state_dict" in state_obj:
                scheduler.load_state_dict(state_obj["scheduler_state_dict"])
            restored_info["sampler_state"] = state_obj.get("sampler_state", {})

        rng_path = ckpt_dir / "rng_state.json"
        if restore_rng and rng_path.is_file():
            restore_rng_state(json.loads(rng_path.read_text(encoding="utf-8")))

        return restored_info

    def export_inference_checkpoint(
        self,
        source_target: str | Path,
        export_dir: str | Path,
        tokenizer_dir: str | Path | None = None,
    ) -> Path:
        """Export a verified, lightweight inference-only bundle (no optimizer state)."""
        src_dir = self.resolve_checkpoint_path(source_target)
        verification = verify_checkpoint_directory(src_dir, check_tensor_finiteness=True)
        src_manifest = json.loads((src_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))

        out_dir = Path(export_dir).resolve()
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = out_dir.parent / f".tmp-export-{uuid.uuid4().hex[:8]}"
        staging.mkdir(parents=True, exist_ok=False)

        try:
            weights_dst = staging / "model.safetensors"
            cfg_dst = staging / "model_config.json"
            shutil.copy2(src_dir / "model.safetensors", weights_dst)
            shutil.copy2(src_dir / "model_config.json", cfg_dst)

            exported_manifest = {
                **src_manifest,
                "checkpoint_type": "inference_export",
                "source_checkpoint_sha256": verification.master_sha256,
                "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            manifest_dst = _atomic_write_json(staging / "checkpoint_manifest.json", exported_manifest)

            tracked = [weights_dst, cfg_dst, manifest_dst]
            if tokenizer_dir is not None:
                tok_src = Path(tokenizer_dir).resolve()
                tok_dst = staging / "tokenizer"
                shutil.copytree(tok_src, tok_dst)

            file_hashes = {f.name: compute_file_sha256(f) for f in tracked}
            master_sha256 = compute_master_sha256(file_hashes)
            _atomic_write_json(
                staging / "checksums.sha256.json",
                {
                    "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
                    "master_sha256": master_sha256,
                    "files": file_hashes,
                },
            )

            if out_dir.exists():
                shutil.rmtree(out_dir)
            os.replace(staging, out_dir)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

        return out_dir
