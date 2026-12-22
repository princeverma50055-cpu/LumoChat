"""Weight-decay-aware AdamW optimizer builder for LUMO Pro."""

from __future__ import annotations

import inspect

import torch
import torch.nn as nn

from lumo_foundation.training.config import TrainingConfig


def build_adamw_optimizer(
    model: nn.Module,
    config: TrainingConfig,
    device: torch.device,
) -> torch.optim.AdamW:
    """Create AdamW with weight decay only on >=2D non-normalization weights.

    Deduplicates tied parameters (e.g., embed_tokens.weight == lm_head.weight)
    so PyTorch never encounters duplicate parameter group entries.
    """
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        if param.ndim < 2 or "norm" in name.lower() or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    adamw_kwargs: dict[str, object] = {
        "lr": config.learning_rate,
        "betas": (config.adam_beta1, config.adam_beta2),
        "eps": config.adam_eps,
    }
    if device.type == "cuda":
        sig = inspect.signature(torch.optim.AdamW)
        if "fused" in sig.parameters:
            adamw_kwargs["fused"] = True

    return torch.optim.AdamW(param_groups, **adamw_kwargs)  # type: ignore[arg-type]
