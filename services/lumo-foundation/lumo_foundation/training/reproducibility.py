"""Deterministic seeding and full reproducibility provenance recording."""

from __future__ import annotations

import os
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch

from lumo_foundation.hardware.detect import HardwareProfile

REPRODUCIBILITY_CAVEATS: tuple[str, ...] = (
    "Bit-for-bit reproducibility is not guaranteed across different GPU architectures, CUDA/cuDNN versions, or PyTorch releases.",
    "Non-deterministic parallel reductions in CUDA kernels and BF16/FP16 atomic operations can introduce small floating-point drift unless deterministic algorithms are enforced.",
    "Multi-worker DataLoader shuffling requires identical num_workers and dataset shard hashes to match sample ordering.",
)


@dataclass(frozen=True)
class ReproducibilityRecord:
    seed: int
    deterministic_mode: bool
    git_commit: str
    git_dirty: bool | None
    training_config_hash: str
    model_config_hash: str
    model_architecture_version: str
    dataset_manifest_hash: str
    tokenizer_hash: str
    tokenizer_version: str
    python_version: str
    pytorch_version: str
    numpy_version: str
    cuda_version: str | None
    started_at_utc: str
    hardware: dict[str, Any]
    reproducibility_caveats: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, PyTorch CPU, and all available CUDA devices."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def dataloader_worker_init_fn(worker_id: int) -> None:
    """Deterministic worker seeding compatible with PyTorch DataLoader."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_git_revision() -> tuple[str, bool | None]:
    """Read current Git commit hash and dirty state safely (never crashes if git is absent)."""
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
        )
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return commit or "unknown", bool(status_out)
    except Exception:
        return "unknown", None


def collect_reproducibility_record(
    seed: int,
    deterministic: bool,
    training_config_hash: str,
    model_config_hash: str,
    model_architecture_version: str,
    dataset_manifest_hash: str,
    tokenizer_hash: str,
    tokenizer_version: str,
    hardware: HardwareProfile,
) -> ReproducibilityRecord:
    git_commit, git_dirty = get_git_revision()
    return ReproducibilityRecord(
        seed=seed,
        deterministic_mode=deterministic,
        git_commit=git_commit,
        git_dirty=git_dirty,
        training_config_hash=training_config_hash,
        model_config_hash=model_config_hash,
        model_architecture_version=model_architecture_version,
        dataset_manifest_hash=dataset_manifest_hash,
        tokenizer_hash=tokenizer_hash,
        tokenizer_version=tokenizer_version,
        python_version=sys.version.split()[0],
        pytorch_version=torch.__version__,
        numpy_version=np.__version__,
        cuda_version=torch.version.cuda if torch.cuda.is_available() else None,
        started_at_utc=datetime.now(timezone.utc).isoformat(),
        hardware=hardware.to_dict(),
        reproducibility_caveats=list(REPRODUCIBILITY_CAVEATS),
    )
