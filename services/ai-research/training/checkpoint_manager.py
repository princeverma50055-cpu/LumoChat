from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class CheckpointMetadata:
    checkpoint_id: str
    step: int
    epoch: float
    val_loss: float
    train_loss: float
    learning_rate: float
    sha256_manifest: str
    directory_path: str
    created_at_ts: float


class AtomicCheckpointManager:
    """
    Manages fault-tolerant training checkpoints with atomic directory commits,
    SHA-256 integrity verification, and top-K validation loss retention.
    """

    def __init__(
        self,
        base_dir: str | Path = "/tmp/lumo_checkpoints",
        keep_top_k: int = 3,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.keep_top_k = max(1, keep_top_k)
        self.registry: List[CheckpointMetadata] = []

    def save_checkpoint(
        self,
        step: int,
        epoch: float,
        val_loss: float,
        train_loss: float,
        learning_rate: float,
        model_state: Dict[str, Any],
        optimizer_state: Optional[Dict[str, Any]] = None,
    ) -> CheckpointMetadata:
        ckpt_id = f"ckpt_step_{step:07d}"
        final_dir = self.base_dir / ckpt_id
        staging_dir = self.base_dir / f".staging_{ckpt_id}_{int(time.time() * 1000)}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        weights_payload = json.dumps(model_state, sort_keys=True).encode("utf-8")
        sha_digest = hashlib.sha256(weights_payload).hexdigest()

        (staging_dir / "model_weights.json").write_bytes(weights_payload)
        if optimizer_state is not None:
            (staging_dir / "optimizer_state.json").write_text(
                json.dumps(optimizer_state, sort_keys=True), encoding="utf-8"
            )

        meta = CheckpointMetadata(
            checkpoint_id=ckpt_id,
            step=step,
            epoch=round(epoch, 4),
            val_loss=round(val_loss, 6),
            train_loss=round(train_loss, 6),
            learning_rate=learning_rate,
            sha256_manifest=sha_digest,
            directory_path=str(final_dir),
            created_at_ts=time.time(),
        )
        (staging_dir / "metadata.json").write_text(
            json.dumps(asdict(meta), indent=2), encoding="utf-8"
        )

        # Atomic replace
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(staging_dir, final_dir)

        self.registry.append(meta)
        self._prune_old_checkpoints()
        return meta

    def load_best_checkpoint(self) -> Optional[Dict[str, Any]]:
        if not self.registry:
            return None
        best_meta = min(self.registry, key=lambda m: m.val_loss)
        return self.load_checkpoint_by_id(best_meta.checkpoint_id)

    def load_checkpoint_by_id(self, checkpoint_id: str) -> Dict[str, Any]:
        ckpt_dir = self.base_dir / checkpoint_id
        meta_path = ckpt_dir / "metadata.json"
        weights_path = ckpt_dir / "model_weights.json"

        if not meta_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(f"Checkpoint '{checkpoint_id}' is missing required files.")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw_weights = weights_path.read_bytes()
        computed_sha = hashlib.sha256(raw_weights).hexdigest()

        if computed_sha != meta["sha256_manifest"]:
            raise ValueError(
                f"Corrupted checkpoint '{checkpoint_id}': SHA-256 mismatch "
                f"({computed_sha} != {meta['sha256_manifest']})"
            )

        return {
            "metadata": meta,
            "model_state": json.loads(raw_weights.decode("utf-8")),
        }

    def _prune_old_checkpoints(self) -> None:
        if len(self.registry) <= self.keep_top_k:
            return
        # Sort by validation loss ascending (keep lowest val_loss + always keep most recent step)
        latest_step_ckpt = max(self.registry, key=lambda m: m.step)
        sorted_by_loss = sorted(self.registry, key=lambda m: m.val_loss)

        protected_ids = {m.checkpoint_id for m in sorted_by_loss[: self.keep_top_k]}
        protected_ids.add(latest_step_ckpt.checkpoint_id)

        retained: List[CheckpointMetadata] = []
        for meta in self.registry:
            if meta.checkpoint_id in protected_ids:
                retained.append(meta)
            else:
                shutil.rmtree(meta.directory_path, ignore_errors=True)
        self.registry = retained
