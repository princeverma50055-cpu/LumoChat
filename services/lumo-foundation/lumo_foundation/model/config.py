"""Configuration and validation for the LUMO Pro foundation model."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import yaml

DTypeName = Literal["float32", "bfloat16", "float16"]

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


@dataclass
class LumoProConfig:
    """Complete architectural specification for LUMO Pro decoder-only Transformer.

    Default values represent the ~52.18M parameter initial experimental baseline.
    """

    model_id: str = "lumo-pro"
    architecture_version: str = "lumo-pro-v1"
    vocab_size: int = 32768
    hidden_size: int = 512
    intermediate_size: int = 1408
    num_hidden_layers: int = 12
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int | None = None
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    use_bias: bool = False
    dtype: DTypeName = "float32"
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0

    def __post_init__(self) -> None:
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads != 0:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) must be divisible by "
                    f"num_attention_heads ({self.num_attention_heads}) when head_dim is not set."
                )
            self.head_dim = self.hidden_size // self.num_attention_heads
        self.validate()

    def validate(self) -> None:
        """Validate dimensional invariants and prevent unsafe accidental allocations."""
        positive_ints = {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim or 0,
            "max_position_embeddings": self.max_position_embeddings,
        }
        for name, val in positive_ints.items():
            if not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}.")

        if self.head_dim is None or self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be a positive even integer for RoPE.")

        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads}) for Grouped-Query Attention."
            )

        if self.rope_theta <= 1.0:
            raise ValueError(f"rope_theta must be > 1.0, got {self.rope_theta}.")
        if self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be > 0.0, got {self.rms_norm_eps}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")
        if not (0.0 <= self.attention_dropout < 1.0):
            raise ValueError(
                f"attention_dropout must be in [0.0, 1.0), got {self.attention_dropout}."
            )
        if self.initializer_range <= 0.0:
            raise ValueError(f"initializer_range must be > 0.0, got {self.initializer_range}.")
        if self.dtype not in _DTYPE_MAP:
            raise ValueError(f"Unsupported dtype {self.dtype!r}; choose from {list(_DTYPE_MAP)}.")

        for tok_name, tok_id in (
            ("bos_token_id", self.bos_token_id),
            ("eos_token_id", self.eos_token_id),
            ("pad_token_id", self.pad_token_id),
        ):
            if not (0 <= tok_id < self.vocab_size):
                raise ValueError(
                    f"{tok_name} ({tok_id}) must be within [0, vocab_size={self.vocab_size})."
                )

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def torch_dtype(self) -> torch.dtype:
        return _DTYPE_MAP[self.dtype]

    def estimate_parameter_count(self) -> int:
        """Exact analytical parameter count matching LumoProForCausalLM."""
        assert self.head_dim is not None
        embed_params = self.vocab_size * self.hidden_size
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim

        attn_weights = (
            self.hidden_size * q_dim
            + 2 * (self.hidden_size * kv_dim)
            + q_dim * self.hidden_size
        )
        attn_bias = (q_dim + 2 * kv_dim + self.hidden_size) if self.use_bias else 0

        mlp_weights = 3 * (self.hidden_size * self.intermediate_size)
        mlp_bias = (2 * self.intermediate_size + self.hidden_size) if self.use_bias else 0

        norm_per_layer = 2 * self.hidden_size
        per_layer = attn_weights + attn_bias + mlp_weights + mlp_bias + norm_per_layer
        final_norm = self.hidden_size
        lm_head = 0 if self.tie_word_embeddings else (self.vocab_size * self.hidden_size)

        return embed_params + self.num_hidden_layers * per_layer + final_norm + lm_head

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() in {".yml", ".yaml"}:
            out.write_text(yaml.safe_dump(self.to_dict(), sort_keys=True), encoding="utf-8")
        else:
            out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LumoProConfig:
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path) -> LumoProConfig:
        src = Path(path)
        raw = src.read_text(encoding="utf-8")
        data = yaml.safe_load(raw) if src.suffix.lower() in {".yml", ".yaml"} else json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping in config file {src}, got {type(data).__name__}.")
        return cls.from_dict(data)


def get_preset_config(
    preset: Literal["tiny-cpu", "50m", "100m", "500m"] = "50m",
    vocab_size: int | None = None,
) -> LumoProConfig:
    """Return a validated experimental scaling preset without hardcoding frontier sizes."""
    presets: dict[str, dict[str, Any]] = {
        "tiny-cpu": {
            "vocab_size": 4096,
            "hidden_size": 128,
            "intermediate_size": 384,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "max_position_embeddings": 256,
            "tie_word_embeddings": True,
        },
        "50m": {
            "vocab_size": 32768,
            "hidden_size": 512,
            "intermediate_size": 1408,
            "num_hidden_layers": 12,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "max_position_embeddings": 2048,
            "tie_word_embeddings": True,
        },
        "100m": {
            "vocab_size": 32768,
            "hidden_size": 768,
            "intermediate_size": 2048,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "max_position_embeddings": 2048,
            "tie_word_embeddings": True,
        },
        "500m": {
            "vocab_size": 32768,
            "hidden_size": 1280,
            "intermediate_size": 3584,
            "num_hidden_layers": 26,
            "num_attention_heads": 20,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": True,
        },
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset {preset!r}. Choose from {list(presets)}.")
    cfg_kwargs = dict(presets[preset])
    if vocab_size is not None:
        cfg_kwargs["vocab_size"] = vocab_size
    return LumoProConfig(**cfg_kwargs)
