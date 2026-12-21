"""Causal Grouped-Query Attention (GQA) with RoPE, padding & document-boundary masking."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lumo_foundation.model.config import LumoProConfig
from lumo_foundation.model.rope import apply_rotary_pos_emb


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads (B, n_kv, S, D) -> (B, n_kv * n_rep, S, D) without extra parameters."""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
    return expanded.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


def build_causal_attention_mask(
    batch_size: int,
    query_len: int,
    key_len: int,
    device: torch.device,
    attention_mask: torch.Tensor | None = None,
    document_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build boolean allow-mask (B, 1, Q, K) where True means attention is permitted.

    Handles:
    1. Strict causal visibility (supports KV-cache offsets where key_len >= query_len).
    2. Key/query padding mask (attention_mask: 1=token, 0=pad).
    3. Document-boundary isolation for packed sequences (document_ids: integer doc IDs).
    4. All-masked query safeguard so softmax never receives an all-(-inf) row.

    Returns:
        allow_mask: Bool tensor (B, 1, Q, K), guaranteed >= 1 True per query row.
        query_valid_mask: Optional float/bool tensor (B, 1, Q, 1) to zero padded query outputs.
    """
    past_len = key_len - query_len
    q_pos = torch.arange(past_len, key_len, device=device)
    k_pos = torch.arange(key_len, device=device)
    causal = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # (Q, K)
    allow = causal.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, query_len, key_len).clone()

    query_valid_mask: torch.Tensor | None = None

    if attention_mask is not None:
        if attention_mask.shape != (batch_size, key_len):
            raise ValueError(
                f"attention_mask must have shape ({batch_size}, {key_len}), "
                f"got {tuple(attention_mask.shape)}"
            )
        key_valid = attention_mask.to(dtype=torch.bool, device=device)  # (B, K)
        allow = allow & key_valid[:, None, None, :]
        query_valid_mask = key_valid[:, -query_len:][:, None, :, None]  # (B, 1, Q, 1)

    if document_ids is not None:
        if document_ids.shape != (batch_size, key_len):
            raise ValueError(
                f"document_ids must have shape ({batch_size}, {key_len}), "
                f"got {tuple(document_ids.shape)}"
            )
        doc_k = document_ids.to(device=device)
        doc_q = doc_k[:, -query_len:]
        same_doc = doc_q[:, None, :, None] == doc_k[:, None, None, :]
        allow = allow & same_doc

    # Guarantee every query row can attend to at least 1 position so softmax(-inf) never yields NaN.
    row_has_any = allow.any(dim=-1, keepdim=True)  # (B, 1, Q, 1)
    if not bool(row_has_any.all()):
        fallback = torch.zeros_like(allow)
        fallback[..., 0] = True
        allow = torch.where(row_has_any, allow, fallback)

    return allow, query_valid_mask


class LumoGroupedQueryAttention(nn.Module):
    """Multi-head / Grouped-Query Causal Self-Attention with RoPE."""

    def __init__(self, config: LumoProConfig) -> None:
        super().__init__()
        assert config.head_dim is not None
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_key_value_groups
        self.head_dim = config.head_dim
        self.attention_dropout = config.attention_dropout

        q_out = self.num_heads * self.head_dim
        kv_out = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(self.hidden_size, q_out, bias=config.use_bias)
        self.k_proj = nn.Linear(self.hidden_size, kv_out, bias=config.use_bias)
        self.v_proj = nn.Linear(self.hidden_size, kv_out, bias=config.use_bias)
        self.o_proj = nn.Linear(q_out, self.hidden_size, bias=config.use_bias)
        self.attn_drop = nn.Dropout(self.attention_dropout)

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
        batch_size, query_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(batch_size, query_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(batch_size, query_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(batch_size, query_len, self.num_kv_heads, self.head_dim)

        q = q.transpose(1, 2)  # (B, H, Q, D)
        k = k.transpose(1, 2)  # (B, H_kv, Q, D)
        v = v.transpose(1, 2)  # (B, H_kv, Q, D)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        present_key_value = (k, v) if use_cache else None
        key_len = k.shape[2]

        k_expanded = repeat_kv(k, self.num_kv_groups)
        v_expanded = repeat_kv(v, self.num_kv_groups)

        allow_mask, query_valid_mask = build_causal_attention_mask(
            batch_size=batch_size,
            query_len=query_len,
            key_len=key_len,
            device=hidden_states.device,
            attention_mask=attention_mask,
            document_ids=document_ids,
        )

        attn_weights: torch.Tensor | None = None
        if output_attentions:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k_expanded.transpose(-2, -1)) * scale
            neg_inf = torch.finfo(scores.dtype).min
            scores = scores.masked_fill(~allow_mask, neg_inf)
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            probs = self.attn_drop(probs)
            attn_weights = probs
            attn_output = torch.matmul(probs, v_expanded)
        else:
            drop_p = self.attention_dropout if self.training else 0.0
            attn_output = F.scaled_dot_product_attention(
                q,
                k_expanded,
                v_expanded,
                attn_mask=allow_mask,
                dropout_p=drop_p,
                is_causal=False,
            )

        if query_valid_mask is not None:
            attn_output = attn_output * query_valid_mask.to(attn_output.dtype)

        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, query_len, self.num_heads * self.head_dim
        )
        projected = self.o_proj(attn_output)
        return projected, present_key_value, attn_weights
