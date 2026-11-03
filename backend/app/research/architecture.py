from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

@dataclass
class LumoTransformerConfig:
    model_name: str = "LUMO-1-7B-Base"
    vocab_size: int = 128256
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8  # 4:1 Grouped-Query Attention (GQA) ratio
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads (GQA ratio)")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    def estimate_parameter_breakdown(self) -> Dict[str, int]:
        """Computes exact parameter counts across embeddings, GQA projections, SwiGLU, and norms."""
        embed_params = self.vocab_size * self.hidden_size
        lm_head_params = 0 if self.tie_word_embeddings else (self.vocab_size * self.hidden_size)

        # Per-layer GQA: Wq (H x H), Wk (H x KV_dim), Wv (H x KV_dim), Wo (H x H)
        kv_dim = self.num_key_value_heads * self.head_dim
        gqa_per_layer = (2 * self.hidden_size * self.hidden_size) + (2 * self.hidden_size * kv_dim)

        # Per-layer SwiGLU: gate_proj (H x I), up_proj (H x I), down_proj (I x H)
        swiglu_per_layer = 3 * self.hidden_size * self.intermediate_size

        # Per-layer RMSNorms (input_layernorm + post_attention_layernorm)
        norms_per_layer = 2 * self.hidden_size

        total_layers_params = self.num_hidden_layers * (
            gqa_per_layer + swiglu_per_layer + norms_per_layer
        )
        final_norm_params = self.hidden_size
        total_params = embed_params + total_layers_params + final_norm_params + lm_head_params

        return {
            "embedding_params": embed_params,
            "per_layer_gqa_params": gqa_per_layer,
            "per_layer_swiglu_params": swiglu_per_layer,
            "total_transformer_blocks_params": total_layers_params,
            "lm_head_params": lm_head_params,
            "total_parameters": total_params,
        }


class LumoRMSNorm:
    """Root Mean Square Layer Normalization: y = (x / sqrt(mean(x^2) + eps)) * weight."""
    def __init__(self, dim: int, eps: float = 1e-5):
        self.dim = dim
        self.eps = eps
        self.weight: List[float] = [1.0] * dim

    def forward_vector(self, x: List[float]) -> List[float]:
        if len(x) != self.dim:
            raise ValueError(f"Expected vector of dim {self.dim}, got {len(x)}")
        ms = sum(v * v for v in x) / self.dim
        inv_rms = 1.0 / math.sqrt(ms + self.eps)
        return [v * inv_rms * w for v, w in zip(x, self.weight)]


class RotaryPositionEmbedding:
    """Rotary Position Embedding (RoPE) with configurable base theta (500,000 for 32k context)."""
    def __init__(self, head_dim: int, max_seq_len: int = 32768, theta: float = 500000.0):
        if head_dim % 2 != 0:
            raise ValueError("RoPE head_dim must be even.")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.inv_freq = [
            1.0 / (self.theta ** (float(i) / self.head_dim))
            for i in range(0, self.head_dim, 2)
        ]

    def apply_rotary_pos_emb(self, vec: List[float], position_idx: int) -> List[float]:
        if len(vec) != self.head_dim:
            raise ValueError(f"Expected head vector of length {self.head_dim}")
        out = [0.0] * self.head_dim
        half = self.head_dim // 2
        for i in range(half):
            angle = position_idx * self.inv_freq[i]
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            x1 = vec[i]
            x2 = vec[i + half]
            out[i] = (x1 * cos_a) - (x2 * sin_a)
            out[i + half] = (x2 * cos_a) + (x1 * sin_a)
        return out


class LumoSwiGLUMLP:
    """SwiGLU Feed-Forward Network: down_proj(SiLU(gate_proj(x)) * up_proj(x))."""
    @staticmethod
    def silu(val: float) -> float:
        return val / (1.0 + math.exp(-max(-40.0, min(40.0, val))))

    @classmethod
    def forward_elementwise(cls, gate_activations: List[float], up_activations: List[float]) -> List[float]:
        if len(gate_activations) != len(up_activations):
            raise ValueError("gate and up activation vectors must have identical length")
        return [cls.silu(g) * u for g, u in zip(gate_activations, up_activations)]


class GroupedQueryAttention:
    """Grouped-Query Attention (GQA) repeating KV heads across query head groups."""
    def __init__(self, config: LumoTransformerConfig):
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_groups = config.num_key_value_groups
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def repeat_kv_heads(self, kv_heads: List[List[float]]) -> List[List[float]]:
        """Broadcasts num_kv_heads to match num_attention_heads."""
        if len(kv_heads) != self.num_kv_heads:
            raise ValueError(f"Expected {self.num_kv_heads} KV heads, got {len(kv_heads)}")
        expanded: List[List[float]] = []
        for kv in kv_heads:
            for _ in range(self.num_groups):
                expanded.append(list(kv))
        return expanded

    def scaled_dot_product(self, q_head: List[float], k_head: List[float]) -> float:
        return sum(q * k for q, k in zip(q_head, k_head)) * self.scale
