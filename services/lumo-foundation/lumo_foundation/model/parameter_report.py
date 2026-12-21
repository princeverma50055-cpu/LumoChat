"""Exact parameter accounting and memory estimation for LUMO Pro."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch.nn as nn

from lumo_foundation.model.config import LumoProConfig


@dataclass(frozen=True)
class ParameterReport:
    model_id: str
    architecture_version: str
    total_parameters: int
    trainable_parameters: int
    non_embedding_parameters: int
    embedding_parameters: int
    attention_parameters: int
    mlp_parameters: int
    norm_parameters: int
    lm_head_parameters: int
    tie_word_embeddings: bool
    analytical_estimate: int
    matches_analytical_estimate: bool
    approx_weights_mb_fp32: float
    approx_weights_mb_bf16: float
    approx_adamw_training_state_mb_fp32: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_parameter_report(model: nn.Module, config: LumoProConfig) -> ParameterReport:
    """Count unique parameters in a model without double-counting tied weights."""
    seen_ids: set[int] = set()
    total = 0
    trainable = 0
    embedding = 0
    attention = 0
    mlp = 0
    norm = 0
    lm_head = 0

    for name, param in model.named_parameters():
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        count = param.numel()
        total += count
        if param.requires_grad:
            trainable += count

        if "embed_tokens" in name:
            embedding += count
        elif "lm_head" in name:
            lm_head += count
        elif "self_attn" in name:
            attention += count
        elif ".mlp." in name:
            mlp += count
        elif "norm" in name:
            norm += count

    analytical = config.estimate_parameter_count()
    mb = 1024.0 * 1024.0
    # Weights (4B) + Gradients (4B) + AdamW m & v (8B) = 16 bytes/param baseline (excludes activations)
    return ParameterReport(
        model_id=config.model_id,
        architecture_version=config.architecture_version,
        total_parameters=total,
        trainable_parameters=trainable,
        non_embedding_parameters=total - embedding,
        embedding_parameters=embedding,
        attention_parameters=attention,
        mlp_parameters=mlp,
        norm_parameters=norm,
        lm_head_parameters=lm_head,
        tie_word_embeddings=config.tie_word_embeddings,
        analytical_estimate=analytical,
        matches_analytical_estimate=(total == analytical),
        approx_weights_mb_fp32=round((total * 4) / mb, 2),
        approx_weights_mb_bf16=round((total * 2) / mb, 2),
        approx_adamw_training_state_mb_fp32=round((total * 16) / mb, 2),
    )
