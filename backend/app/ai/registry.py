from __future__ import annotations
from dataclasses import dataclass, field
import os
from typing import Any, Dict, List, Tuple

OFFICIAL_LUMO_MODEL_IDS: Tuple[str, ...] = (
    "lumo-lite",
    "lumo-pro",
    "lumo-pro-ultra",
    "lumo-argon-ultra",
)

SHARED_DISCLOSURE = (
    "Uses self-hosted open-weight checkpoints; multiple LUMO profiles may share an underlying checkpoint with distinct token, context, and thinking budgets."
)

@dataclass
class AIModelConfig:
    slug: str
    display_name: str
    provider_type: str
    base_url: str
    context_window: int
    supports_vision: bool
    supports_tools: bool
    is_default: bool = False
    power_tier: int = 2
    max_output_tokens: int = 4096
    target_lines: int = 1500
    allowed_thinking_modes: List[str] = field(default_factory=lambda: ["fast", "standard", "high"])
    default_thinking_mode: str = "fast"
    checkpoint_mapping: str = "Qwen2.5-7B-Instruct-GGUF"
    model_version: str = "1.0.0"
    supported_tasks: List[str] = field(default_factory=lambda: ["chat", "code", "reasoning"])
    hardware_requirements: str = "8GB+ RAM or 8GB+ VRAM"
    usage_limits: str = "Standard per-request token budget enforced"
    unlimited_product_mode: bool = False
    supports_chunk_continuation: bool = False
    is_official_profile: bool = False
    shared_checkpoint_disclosure: str = SHARED_DISCLOSURE
    metadata: Dict[str, Any] = field(default_factory=dict)

class ModelRegistry:
    def __init__(self) -> None:
        u = os.getenv("LUMO_VLLM_URL") or os.getenv("LUMO_INFERENCE_URL") or "http://localhost:8001/v1"
        ol = os.getenv("LUMO_OLLAMA_URL") or "http://localhost:11434"
        self._models: Dict[str, AIModelConfig] = {
            "lumo-lite": AIModelConfig(
                "lumo-lite", "⚡ LUMO Lite", "llama_cpp", u, 16384, False, False, False, 1,
                512, 60, ["fast"], "fast", "Qwen2.5-7B-Instruct-GGUF (Q4_K_M)", "1.0.0-lite",
                ["greetings", "quick-qa", "calculations", "concise-help"], "6GB+ RAM (llama.cpp)",
                "512 max output tokens (~60 lines target)", False, False, True,
            ),
            "lumo-pro": AIModelConfig(
                "lumo-pro", "✦ LUMO Pro", "vllm", u, 65536, True, True, False, 2,
                4096, 1500, ["fast", "standard", "high"], "standard", "Qwen2.5-7B-Instruct-GGUF (Q5_K_M)", "1.0.0-pro",
                ["chat", "coding", "stories", "technical-analysis", "research"], "12GB+ RAM or 8GB+ VRAM",
                "4,096 max output tokens (~1,500 lines target)", False, False, True,
            ),
            "lumo-pro-ultra": AIModelConfig(
                "lumo-pro-ultra", "🚀 LUMO Pro Ultra", "vllm", u, 131072, True, True, False, 3,
                16384, 5000, ["standard", "high"], "high", "Qwen2.5-14B-Instruct-AWQ", "1.0.0-pro-ultra",
                ["deep-reasoning", "architecture", "advanced-coding", "long-documents", "research"], "16GB+ VRAM (vLLM)",
                "16,384 max output tokens (~5,000 lines target)", False, True, True,
            ),
            "lumo-argon-ultra": AIModelConfig(
                "lumo-argon-ultra", "🔥 LUMO Argon Ultra", "vllm", u, 262144, True, True, False, 4,
                32768, 14500, ["high"], "high", "Qwen2.5-14B-Instruct-AWQ (Multi-Chunk Profile)", "1.0.0-argon-ultra",
                ["multi-stage-projects", "long-form-generation", "14500-line-chunked", "deep-reasoning"], "24GB+ VRAM (vLLM)",
                "32,768 tokens/window + chunked continuation (14,500+ lines)", True, True, True,
            ),
            "lumo-7b-instruct": AIModelConfig("lumo-7b-instruct", "LUMO 7B Instruct", "vllm", u, 32768, False, True, True, 2, 4096, 1500),
            "lumo-coder-14b": AIModelConfig("lumo-coder-14b", "LUMO Coder 14B", "vllm", u, 65536, False, True, False, 3, 8192, 3000),
            "lumo-vision-7b": AIModelConfig("lumo-vision-7b", "LUMO Vision 7B", "vllm", u, 16384, True, False, False, 2, 2048, 800),
            "lumo-local-llama3": AIModelConfig("lumo-local-llama3", "LUMO Local Llama 3", "ollama", ol, 8192, False, True, False, 1, 2048, 800),
        }

    def get_model(self, slug: str) -> AIModelConfig:
        clean = (slug or "").strip().lower()
        if clean not in self._models:
            raise ValueError(f"Model '{slug}' not found in registry.")
        return self._models[clean]

    def list_models(self) -> List[AIModelConfig]:
        return list(self._models.values())

    def list_official_profiles(self) -> List[AIModelConfig]:
        return [self._models[k] for k in OFFICIAL_LUMO_MODEL_IDS]

    def get_default_model(self) -> AIModelConfig:
        for m in self._models.values():
            if m.is_default:
                return m
        return self._models["lumo-7b-instruct"]

model_registry = ModelRegistry()
