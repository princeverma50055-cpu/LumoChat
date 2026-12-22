"""LUMO Pro genuine PyTorch foundation pretraining subpackage."""

from __future__ import annotations

from lumo_foundation.training.config import TrainingConfig
from lumo_foundation.training.metrics import (
    StepMetrics,
    TrainingMetricsTracker,
    TrainingReport,
    ValidationMetrics,
    safe_perplexity,
)
from lumo_foundation.training.optimizer import build_adamw_optimizer
from lumo_foundation.training.reproducibility import (
    ReproducibilityRecord,
    collect_reproducibility_record,
    dataloader_worker_init_fn,
    seed_everything,
)
from lumo_foundation.training.scheduler import create_warmup_cosine_scheduler
from lumo_foundation.training.trainer import (
    CheckpointManagerProtocol,
    LumoPretrainer,
    TrainingOOMError,
)

__all__ = [
    "TrainingConfig",
    "StepMetrics",
    "ValidationMetrics",
    "TrainingReport",
    "TrainingMetricsTracker",
    "safe_perplexity",
    "build_adamw_optimizer",
    "create_warmup_cosine_scheduler",
    "ReproducibilityRecord",
    "seed_everything",
    "dataloader_worker_init_fn",
    "collect_reproducibility_record",
    "CheckpointManagerProtocol",
    "TrainingOOMError",
    "LumoPretrainer",
]
