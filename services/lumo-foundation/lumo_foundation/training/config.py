"""Versioned and validated pretraining configuration for LUMO Pro."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from lumo_foundation.hardware.detect import PrecisionChoice


@dataclass
class TrainingConfig:
    """All configurable hyperparameters and paths for a LUMO Pro pretraining run.

    Defaults are conservative and scale-appropriate; never hardcodes 32K seq_len
    or 2,000-step warmups blindly.
    """

    training_config_version: str = "lumo-train-v1"
    run_name: str = "lumo-pro-pretrain"
    seed: int = 42
    deterministic: bool = False

    # Model & artifact paths
    model_preset: str = "50m"
    model_config_path: str | None = None
    tokenizer_dir: str = "artifacts/lumo-pro/tokenizer/v1"
    tokenized_dir: str = "data/tokenized"
    output_dir: str = "artifacts/lumo-pro/runs/run-001"

    # Batching & sequence length
    seq_len: int = 512
    batch_size: int = 4
    gradient_accumulation_steps: int = 4

    # Optimization (AdamW + warmup + cosine decay)
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    max_grad_norm: float = 1.0

    # Schedule & intervals
    max_steps: int | None = 1000
    num_epochs: int = 1
    eval_interval: int = 100
    eval_max_batches: int | None = 50
    checkpoint_interval: int = 200
    log_interval: int = 10
    early_stopping_patience: int | None = None

    # Compute & memory controls
    precision: PrecisionChoice = "auto"
    gradient_checkpointing: bool = False
    num_workers: int = 0
    pin_memory: bool = False
    allow_cpu_training: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {self.seq_len}.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}."
            )
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}.")
        if not (0.0 <= self.min_learning_rate <= self.learning_rate):
            raise ValueError(
                f"min_learning_rate ({self.min_learning_rate}) must be in [0, learning_rate={self.learning_rate}]."
            )
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}.")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}.")
        if not (0.0 < self.adam_beta1 < 1.0 and 0.0 < self.adam_beta2 < 1.0):
            raise ValueError("adam_beta1 and adam_beta2 must lie in (0, 1).")
        if self.adam_eps <= 0.0:
            raise ValueError(f"adam_eps must be > 0, got {self.adam_eps}.")
        if self.max_grad_norm < 0.0:
            raise ValueError(f"max_grad_norm must be >= 0, got {self.max_grad_norm}.")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1 when set, got {self.max_steps}.")
        if self.max_steps is None and self.num_epochs < 1:
            raise ValueError("Either max_steps >= 1 or num_epochs >= 1 must be set.")
        if self.eval_interval < 1 or self.log_interval < 1 or self.checkpoint_interval < 1:
            raise ValueError("eval_interval, log_interval, and checkpoint_interval must be >= 1.")
        if self.early_stopping_patience is not None and self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be >= 1 when enabled.")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}.")

    @property
    def tokens_per_optimizer_step(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps * self.seq_len

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() in {".yml", ".yaml"}:
            out.write_text(yaml.safe_dump(self.to_dict(), sort_keys=True), encoding="utf-8")
        else:
            out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> TrainingConfig:
        src = Path(path)
        raw = src.read_text(encoding="utf-8")
        data = yaml.safe_load(raw) if src.suffix.lower() in {".yml", ".yaml"} else json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping in training config {src}, got {type(data).__name__}.")
        return cls(**data)
