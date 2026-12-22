"""Real training and validation metrics tracking and report generation."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def safe_perplexity(loss: float) -> float:
    """Compute exp(loss) safely without OverflowError on early high-loss steps."""
    if not math.isfinite(loss):
        return float("inf")
    return math.exp(min(loss, 50.0))


@dataclass(frozen=True)
class StepMetrics:
    step: int
    epoch: int
    train_loss: float
    train_perplexity: float
    grad_norm: float
    learning_rate: float
    tokens_in_step: int
    total_tokens_seen: int
    step_time_sec: float
    tokens_per_sec: float
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ValidationMetrics:
    step: int
    epoch: int
    val_loss: float
    val_perplexity: float
    eval_batches: int
    eval_tokens: int
    eval_time_sec: float
    is_best: bool
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingReport:
    run_name: str
    status: str
    termination_reason: str
    global_step: int
    epochs_completed: int
    total_tokens_seen: int
    initial_train_loss: float | None
    final_train_loss: float | None
    best_val_loss: float | None
    best_val_perplexity: float | None
    best_val_step: int | None
    elapsed_wall_sec: float
    started_at_utc: str
    finished_at_utc: str
    model_parameter_report: dict[str, Any]
    initialization_verification: dict[str, Any]
    preflight_report: dict[str, Any]
    reproducibility: dict[str, Any]
    step_history_count: int = 0
    validation_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out


class TrainingMetricsTracker:
    """Appends real training/validation records to JSONL and retains in-memory summaries."""

    def __init__(self, log_file: Path) -> None:
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.step_history: list[StepMetrics] = []
        self.val_history: list[ValidationMetrics] = []
        self.best_val_loss: float | None = None
        self.best_val_step: int | None = None

    def _append_jsonl(self, kind: str, payload: dict[str, Any]) -> None:
        record = {"type": kind, **payload}
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    def record_step(self, metrics: StepMetrics) -> None:
        self.step_history.append(metrics)
        self._append_jsonl("train_step", metrics.to_dict())

    def record_validation(
        self,
        step: int,
        epoch: int,
        val_loss: float,
        eval_batches: int,
        eval_tokens: int,
        eval_time_sec: float,
    ) -> ValidationMetrics:
        is_best = self.best_val_loss is None or val_loss < self.best_val_loss
        if is_best:
            self.best_val_loss = val_loss
            self.best_val_step = step

        vm = ValidationMetrics(
            step=step,
            epoch=epoch,
            val_loss=round(val_loss, 6),
            val_perplexity=round(safe_perplexity(val_loss), 4),
            eval_batches=eval_batches,
            eval_tokens=eval_tokens,
            eval_time_sec=round(eval_time_sec, 4),
            is_best=is_best,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.val_history.append(vm)
        self._append_jsonl("validation", vm.to_dict())
        return vm
