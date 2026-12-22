"""Linear warmup + cosine decay learning rate scheduler for LUMO Pro."""

from __future__ import annotations

import math

import torch


def create_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a step-based linear warmup -> cosine decay LR scheduler.

    Automatically clamps warmup_steps if a short run has total_steps <= warmup_steps
    so learning rate still progresses cleanly without division-by-zero errors.
    """
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}.")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0.0, 1.0], got {min_lr_ratio}.")

    eff_warmup = max(0, min(warmup_steps, max(0, total_steps - 1)))

    def lr_lambda(current_step: int) -> float:
        if eff_warmup > 0 and current_step < eff_warmup:
            return float(current_step + 1) / float(eff_warmup)
        if current_step >= total_steps:
            return min_lr_ratio
        decay_span = max(1, total_steps - eff_warmup)
        progress = float(current_step - eff_warmup) / float(decay_span)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
