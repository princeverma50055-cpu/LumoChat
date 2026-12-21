"""From-scratch random weight initialization and verification for LUMO Pro."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from lumo_foundation.model.config import LumoProConfig
from lumo_foundation.model.normalization import RMSNorm


def initialize_lumo_weights(model: nn.Module, config: LumoProConfig) -> None:
    """Initialize all LUMO Pro parameters from scratch (no pretrained weights).

    - Linear and Embedding weights: Normal(0, initializer_range)
    - Residual output projections (`o_proj`, `down_proj`): scaled by 1 / sqrt(2 * num_hidden_layers)
    - RMSNorm weights: 1.0
    - Optional biases: 0.0
    """
    std = float(config.initializer_range)
    residual_std = std / math.sqrt(2.0 * config.num_hidden_layers)

    for module_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            target_std = (
                residual_std
                if (module_name.endswith("o_proj") or module_name.endswith("down_proj"))
                else std
            )
            nn.init.normal_(module.weight, mean=0.0, std=target_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)


def verify_random_initialization(model: nn.Module) -> dict[str, Any]:
    """Verify that model parameters are finite, non-degenerate, and freshly initialized."""
    checked_tensors = 0
    non_norm_stds: list[float] = []

    for name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise ValueError(f"Non-finite values detected in parameter {name!r}.")
        checked_tensors += 1
        if "norm" not in name and not name.endswith(".bias") and param.numel() > 1:
            tensor_std = float(param.detach().to(torch.float32).std().item())
            if tensor_std <= 0.0:
                raise ValueError(
                    f"Parameter {name!r} appears constant (std={tensor_std}); initialization failed."
                )
            non_norm_stds.append(tensor_std)

    if checked_tensors == 0 or not non_norm_stds:
        raise ValueError("Model contains no trainable weight tensors to verify.")

    return {
        "verified": True,
        "checked_parameter_tensors": checked_tensors,
        "min_weight_std": round(min(non_norm_stds), 6),
        "max_weight_std": round(max(non_norm_stds), 6),
        "mean_weight_std": round(sum(non_norm_stds) / len(non_norm_stds), 6),
    }
