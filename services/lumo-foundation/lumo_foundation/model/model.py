"""LUMO Pro Decoder-Only Causal Transformer Language Model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from lumo_foundation.model.config import LumoProConfig
from lumo_foundation.model.initialization import (
    initialize_lumo_weights,
    verify_random_initialization,
)
from lumo_foundation.model.normalization import RMSNorm
from lumo_foundation.model.parameter_report import ParameterReport, build_parameter_report
from lumo_foundation.model.rope import RotaryEmbedding
from lumo_foundation.model.transformer_block import LumoTransformerBlock


@dataclass
class LumoCausalLMOutput:
    """Structured output returned by LumoProForCausalLM.forward."""

    loss: torch.Tensor | None
    logits: torch.Tensor
    past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class LumoProForCausalLM(nn.Module):
    """Independent LUMO Pro causal Transformer foundation model built from scratch."""

    def __init__(self, config: LumoProConfig) -> None:
        super().__init__()
        config.validate()
        assert config.head_dim is not None
        self.config = config
        self.gradient_checkpointing = False

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_dropout = nn.Dropout(config.dropout)
        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            theta=config.rope_theta,
        )
        self.layers = nn.ModuleList(
            [LumoTransformerBlock(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        initialize_lumo_weights(self, config)
        if config.tie_word_embeddings:
            self.tie_weights()

    def tie_weights(self) -> None:
        """Bind output projection weights to input token embedding table."""
        self.lm_head.weight = self.embed_tokens.weight

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    def get_parameter_report(self) -> ParameterReport:
        return build_parameter_report(self, self.config)

    def verify_initialization(self) -> dict[str, object]:
        return verify_random_initialization(self)

    def _resolve_position_ids(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None,
        past_len: int,
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        if position_ids is not None:
            if position_ids.shape != (batch_size, seq_len):
                raise ValueError(
                    f"position_ids must have shape ({batch_size}, {seq_len}), "
                    f"got {tuple(position_ids.shape)}"
                )
            return position_ids.to(device=input_ids.device, dtype=torch.long)

        pos = torch.arange(past_len, past_len + seq_len, device=input_ids.device, dtype=torch.long)
        return pos.unsqueeze(0).expand(batch_size, seq_len)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
        use_cache: bool = False,
        output_attentions: bool = False,
    ) -> LumoCausalLMOutput:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (batch, seq_len), got {tuple(input_ids.shape)}")
        if input_ids.dtype != torch.long:
            input_ids = input_ids.to(torch.long)

        batch_size, seq_len = input_ids.shape
        past_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        total_len = past_len + seq_len
        if total_len > self.config.max_position_embeddings:
            raise ValueError(
                f"Total sequence length ({total_len}) exceeds max_position_embeddings "
                f"({self.config.max_position_embeddings})."
            )

        if past_key_values is not None and len(past_key_values) != self.config.num_hidden_layers:
            raise ValueError(
                f"Expected {self.config.num_hidden_layers} past_key_values layers, "
                f"got {len(past_key_values)}."
            )

        resolved_pos = self._resolve_position_ids(input_ids, position_ids, past_len)
        hidden_states = self.embed_dropout(self.embed_tokens(input_ids))
        cos, sin = self.rotary_emb(resolved_pos, dtype=hidden_states.dtype)

        next_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        all_attentions: list[torch.Tensor] = []

        use_ckpt = self.gradient_checkpointing and self.training and not use_cache and not output_attentions

        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            if use_ckpt:

                def _layer_fn(
                    hs: torch.Tensor,
                    c: torch.Tensor,
                    s: torch.Tensor,
                    am: torch.Tensor | None,
                    dids: torch.Tensor | None,
                    target_layer: LumoTransformerBlock = layer,
                ) -> torch.Tensor:
                    out_hs, _, _ = target_layer(
                        hidden_states=hs,
                        cos=c,
                        sin=s,
                        attention_mask=am,
                        document_ids=dids,
                        past_key_value=None,
                        use_cache=False,
                        output_attentions=False,
                    )
                    return out_hs

                hidden_states = activation_checkpoint(
                    _layer_fn,
                    hidden_states,
                    cos,
                    sin,
                    attention_mask,
                    document_ids,
                    use_reentrant=False,
                )
            else:
                hidden_states, present_kv, attn_w = layer(
                    hidden_states=hidden_states,
                    cos=cos,
                    sin=sin,
                    attention_mask=attention_mask,
                    document_ids=document_ids,
                    past_key_value=layer_past,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                )
                if use_cache and present_kv is not None:
                    next_cache.append(present_kv)
                if output_attentions and attn_w is not None:
                    all_attentions.append(attn_w)

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)

        loss: torch.Tensor | None = None
        if labels is not None:
            if labels.shape != (batch_size, seq_len):
                raise ValueError(
                    f"labels must match input_ids shape {(batch_size, seq_len)}, "
                    f"got {tuple(labels.shape)}"
                )
            if seq_len < 2:
                raise ValueError("Cannot compute causal next-token loss with seq_len < 2.")
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous().to(dtype=torch.long, device=logits.device)
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return LumoCausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=tuple(next_cache) if use_cache else None,
            attentions=tuple(all_attentions) if output_attentions else None,
        )
