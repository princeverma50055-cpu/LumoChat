"""Rotary Positional Embeddings (RoPE) for LUMO Pro."""

from __future__ import annotations

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """Precomputes and caches cosine/sine rotary tables in float32."""

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 2048,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be a positive even integer, got {head_dim}.")
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.theta = float(theta)

        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_seq_len = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_position_embeddings, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, head_dim)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()
        self._cached_seq_len = seq_len

    def forward(
        self,
        position_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) shaped (batch, 1, seq_len, head_dim) in target dtype."""
        if position_ids.ndim != 2:
            raise ValueError(f"position_ids must be 2D (batch, seq_len), got {position_ids.shape}")
        max_pos = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else 1
        if max_pos > self._cached_seq_len or self.cos_cached.device != position_ids.device:
            new_len = max(max_pos, self._cached_seq_len, self.max_position_embeddings)
            self._build_cache(new_len, device=position_ids.device)

        cos = self.cos_cached[position_ids].unsqueeze(1).to(dtype=dtype)
        sin = self.sin_cached[position_ids].unsqueeze(1).to(dtype=dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors.

    Args:
        q: (batch, num_heads, seq_len, head_dim)
        k: (batch, num_kv_heads, seq_len, head_dim)
        cos: (batch, 1, seq_len, head_dim)
        sin: (batch, 1, seq_len, head_dim)
    """
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed
