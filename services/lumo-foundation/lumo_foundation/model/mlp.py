"""SwiGLU Feed-Forward Network for LUMO Pro."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from lumo_foundation.model.config import LumoProConfig


class LumoSwiGLUMLP(nn.Module):
    """Gated SwiGLU MLP: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, config: LumoProConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.use_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.use_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.use_bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        return self.down_proj(gated)
