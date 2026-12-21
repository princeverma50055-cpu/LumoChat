"""Pre-Normalization Decoder Transformer Block for LUMO Pro."""

from __future__ import annotations

import torch
import torch.nn as nn

from lumo_foundation.model.attention import LumoGroupedQueryAttention
from lumo_foundation.model.config import LumoProConfig
from lumo_foundation.model.mlp import LumoSwiGLUMLP
from lumo_foundation.model.normalization import RMSNorm


class LumoTransformerBlock(nn.Module):
    """Single pre-norm causal Transformer layer."""

    def __init__(self, config: LumoProConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = LumoGroupedQueryAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = LumoSwiGLUMLP(config)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        output_attentions: bool = False,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
        torch.Tensor | None,
    ]:
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        attn_out, present_kv, attn_weights = self.self_attn(
            hidden_states=normed,
            cos=cos,
            sin=sin,
            attention_mask=attention_mask,
            document_ids=document_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
            output_attentions=output_attentions,
        )
        hidden_states = residual + self.resid_dropout(attn_out)

        residual = hidden_states
        mlp_out = self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = residual + self.resid_dropout(mlp_out)

        return hidden_states, present_kv, attn_weights
