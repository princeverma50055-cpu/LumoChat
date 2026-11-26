from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

OFFICIAL_LUMO_MODEL_IDS: Tuple[str, ...] = (
    "lumo-lite",
    "lumo-pro",
    "lumo-pro-ultra",
    "lumo-argon-ultra",
)

SHARED_DISCLOSURE = (
    "Uses self-hosted open-weight checkpoints; multiple LUMO profiles may share an "
    "underlying checkpoint with distinct token, context, and thinking budgets."
)

FORBIDDEN_EXTERNAL_HOSTS = frozenset({
    "api.openai.com",
    "generativelanguage.googleapis.com",
    "api.anthropic.com",
    "api.groq.com",
    "openrouter.ai",
    "api.together.xyz",
    "api.cohere.ai",
    "api.mistral.ai",
})


def _validate_self_hosted_url(url: str) -> bool:
    """Returns False if the URL points to a forbidden external hosted AI provider."""
    if not url:
        return False
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return False
    if not host:
        return False
    for forbidden in FORBIDDEN_EXTERNAL_HOSTS:
        if host == forbidden or host.endswith(f".{forbidden}"):
            return False
    return True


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
    allowed_thinking_modes: List[str] = field(default_factory=lambda: ["fast", "balanced", "standard", "high"])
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
    badge: str = "Standard"
    description: str = "Self-hosted LUMO AI model profile."
    quantization: str = "Q4_K_M"
    license_spdx: str = "Apache-2.0"
    commercial_use_allowed: bool = True
    is_third_party_open_weight: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_availability_status(self) -> Dict[str, Any]:
        """
        Reports honest runtime configuration status without ever pretending a model
        is loaded when no self-hosted endpoint or local weight file is configured.
        """
        if self.base_url and not _validate_self_hosted_url(self.base_url):
            return {
                "available": False,
                "status": "SECURITY_BLOCKED",
                "reason": "External hosted AI provider endpoints are strictly forbidden in LUMO.",
            }

        weights_path = os.getenv("LUMO_MODEL_WEIGHTS_PATH", "").strip()
        has_weights_file = bool(weights_path and Path(weights_path).is_file())
        has_env_url = bool(
            os.getenv("LUMO_LLAMA_CPP_URL")
            or os.getenv("LUMO_VLLM_URL")
            or os.getenv("LUMO_OLLAMA_URL")
            or os.getenv("LUMO_INFERENCE_URL")
            or os.getenv("LUMO_INFERENCE_BASE_URL")
        )

        if has_env_url or has_weights_file:
            return {
                "available": True,
                "status": "CONFIGURED",
                "provider_type": self.provider_type,
                "weights_file_detected": has_weights_file,
            }

        return {
            "available": False,
            "status": "MODEL_NOT_CONFIGURED",
            "reason": (
                "No self-hosted inference URL (LUMO_LLAMA_CPP_URL / LUMO_VLLM_URL / LUMO_OLLAMA_URL) "
                "or GGUF weight file (LUMO_MODEL_WEIGHTS_PATH) is configured."
            ),
        }

    def to_public_dict(self) -> Dict[str, Any]:
        """Safe public representation for Frontend Model Selector & /v1/models."""
        availability = self.get_availability_status()
        return {
            "id": self.slug,
            "slug": self.slug,
            "displayName": self.display_name,
            "badge": self.badge,
            "description": self.description,
            "provider_type": self.provider_type,
            "context_window": self.context_window,
            "contextWindowLabel": f"{self.context_window // 1024}K context",
            "maxOutputTokens": self.max_output_tokens,
            "targetLines": self.target_lines,
            "powerTier": self.power_tier,
            "supportsVision": self.supports_vision,
            "supportsTools": self.supports_tools,
            "supportsChunkContinuation": self.supports_chunk_continuation,
            "allowedThinkingModes": self.allowed_thinking_modes,
            "defaultThinkingMode": self.default_thinking_mode,
            "supportedTasks": self.supported_tasks,
            "hardwareRequirements": self.hardware_requirements,
            "usageLimits": self.usage_limits,
            "quantization": self.quantization,
            "checkpointMapping": self.checkpoint_mapping,
            "licenseSpdx": self.license_spdx,
            "commercialUseAllowed": self.commercial_use_allowed,
            "isThirdPartyOpenWeight": self.is_third_party_open_weight,
            "isOfficialProfile": self.is_official_profile,
            "sharedCheckpointDisclosure": self.shared_checkpoint_disclosure,
            "available": availability["available"],
            "availabilityStatus": availability["status"],
        }


class ModelRegistry:
    def __init__(self) -> None:
        llama_url = (
            os.getenv("LUMO_LLAMA_CPP_URL")
            or os.getenv("LUMO_INFERENCE_URL")
            or "http://localhost:8080/v1"
        )
        vllm_url = (
            os.getenv("LUMO_VLLM_URL")
            or os.getenv("LUMO_INFERENCE_URL")
            or "http://localhost:8001/v1"
        )
        ollama_url = os.getenv("LUMO_OLLAMA_URL") or "http://localhost:11434"

        self._models: Dict[str, AIModelConfig] = {
            "lumo-lite": AIModelConfig(
                slug="lumo-lite",
                display_name="LUMO Lite",
                provider_type="llama_cpp",
                base_url=llama_url,
                context_window=32768,
                supports_vision=False,
                supports_tools=False,
                is_default=False,
                power_tier=1,
                max_output_tokens=4096,
                target_lines=60,
                allowed_thinking_modes=["fast", "balanced"],
                default_thinking_mode="fast",
                checkpoint_mapping="Qwen2.5-7B-Instruct-GGUF (Q4_K_M)",
                model_version="1.0.0-lite",
                supported_tasks=["greetings", "quick-qa", "calculations", "concise-help"],
                hardware_requirements="6GB+ RAM (llama.cpp CPU/GPU)",
                usage_limits="Fast low-latency output budget",
                unlimited_product_mode=False,
                supports_chunk_continuation=False,
                is_official_profile=True,
                badge="Fast",
                description="Low-latency responses for quick everyday questions and drafting.",
                quantization="Q4_K_M",
                license_spdx="Apache-2.0",
            ),
            "lumo-pro": AIModelConfig(
                slug="lumo-pro",
                display_name="LUMO Pro",
                provider_type="vllm",
                base_url=vllm_url,
                context_window=65536,
                supports_vision=True,
                supports_tools=True,
                is_default=False,
                power_tier=2,
                max_output_tokens=8192,
                target_lines=1500,
                allowed_thinking_modes=["fast", "balanced", "standard", "deep", "high"],
                default_thinking_mode="balanced",
                checkpoint_mapping="Qwen2.5-7B-Instruct-GGUF (Q5_K_M)",
                model_version="1.0.0-pro",
                supported_tasks=["chat", "coding", "stories", "technical-analysis", "research"],
                hardware_requirements="12GB+ RAM or 8GB+ VRAM",
                usage_limits="8,192 max output tokens (~1,500 lines target)",
                unlimited_product_mode=False,
                supports_chunk_continuation=False,
                is_official_profile=True,
                badge="Recommended",
                description="Balanced reasoning, coding, analysis, and multimodal understanding.",
                quantization="Q5_K_M",
                license_spdx="Apache-2.0",
            ),
            "lumo-pro-ultra": AIModelConfig(
                slug="lumo-pro-ultra",
                display_name="LUMO Pro Ultra",
                provider_type="vllm",
                base_url=vllm_url,
                context_window=131072,
                supports_vision=True,
                supports_tools=True,
                is_default=False,
                power_tier=3,
                max_output_tokens=16384,
                target_lines=5000,
                allowed_thinking_modes=["balanced", "standard", "deep", "high"],
                default_thinking_mode="high",
                checkpoint_mapping="Qwen2.5-14B-Instruct-AWQ",
                model_version="1.0.0-pro-ultra",
                supported_tasks=["deep-reasoning", "architecture", "advanced-coding", "long-documents", "research"],
                hardware_requirements="16GB+ VRAM (vLLM)",
                usage_limits="16,384 max output tokens (~5,000 lines target)",
                unlimited_product_mode=False,
                supports_chunk_continuation=True,
                is_official_profile=True,
                badge="Deep",
                description="Extended multi-step reasoning, architecture design, and long documents.",
                quantization="AWQ-INT4",
                license_spdx="Apache-2.0",
            ),
            "lumo-argon-ultra": AIModelConfig(
                slug="lumo-argon-ultra",
                display_name="Argon Ultra",
                provider_type="vllm",
                base_url=vllm_url,
                context_window=262144,
                supports_vision=True,
                supports_tools=True,
                is_default=False,
                power_tier=4,
                max_output_tokens=32768,
                target_lines=14500,
                allowed_thinking_modes=["deep", "high"],
                default_thinking_mode="high",
                checkpoint_mapping="Qwen2.5-14B-Instruct-AWQ (Multi-Chunk Profile)",
                model_version="1.0.0-argon-ultra",
                supported_tasks=["multi-stage-projects", "long-form-generation", "14500-line-chunked", "deep-reasoning"],
                hardware_requirements="24GB+ VRAM (vLLM)",
                usage_limits="32,768 tokens/window + chunked continuation (14,500+ lines)",
                unlimited_product_mode=True,
                supports_chunk_continuation=True,
                is_official_profile=True,
                badge="Flagship",
                description="Maximum-precision synthesis for complex research and software engineering.",
                quantization="AWQ-INT4",
                license_spdx="Apache-2.0",
            ),
            # Legacy / Specialized Self-Hosted Profiles (Preserved for backward compatibility)
            "lumo-7b-instruct": AIModelConfig(
                slug="lumo-7b-instruct",
                display_name="LUMO 7B Instruct",
                provider_type="vllm",
                base_url=vllm_url,
                context_window=32768,
                supports_vision=False,
                supports_tools=True,
                is_default=True,
                power_tier=2,
                max_output_tokens=4096,
                target_lines=1500,
                badge="Core",
                description="General-purpose self-hosted 7B instruct checkpoint.",
            ),
            "lumo-coder-14b": AIModelConfig(
                slug="lumo-coder-14b",
                display_name="LUMO Coder 14B",
                provider_type="vllm",
                base_url=vllm_url,
                context_window=65536,
                supports_vision=False,
                supports_tools=True,
                is_default=False,
                power_tier=3,
                max_output_tokens=8192,
                target_lines=3000,
                supported_tasks=["code", "debugging", "refactoring"],
                badge="Code",
                description="Specialized self-hosted 14B coding model.",
            ),
            "lumo-vision-7b": AIModelConfig(
                slug="lumo-vision-7b",
                display_name="LUMO Vision 7B",
                provider_type="vllm",
                base_url=vllm_url,
                context_window=16384,
                supports_vision=True,
                supports_tools=False,
                is_default=False,
                power_tier=2,
                max_output_tokens=2048,
                target_lines=800,
                supported_tasks=["vision", "ocr", "document-understanding"],
                badge="Vision",
                description="Self-hosted multimodal vision-language checkpoint.",
            ),
            "lumo-local-llama3": AIModelConfig(
                slug="lumo-local-llama3",
                display_name="LUMO Local Llama 3",
                provider_type="ollama",
                base_url=ollama_url,
                context_window=8192,
                supports_vision=False,
                supports_tools=True,
                is_default=False,
                power_tier=1,
                max_output_tokens=2048,
                target_lines=800,
                checkpoint_mapping="Meta-Llama-3.1-8B-Instruct",
                license_spdx="Llama-3.1-Community",
                badge="Local Dev",
                description="Optional local development profile via Ollama.",
            ),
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

    def list_public_profiles(self, official_only: bool = True) -> List[Dict[str, Any]]:
        source = self.list_official_profiles() if official_only else self.list_models()
        return [m.to_public_dict() for m in source]

    def resolve_thinking_mode(self, slug: str, requested_mode: Optional[str]) -> str:
        model = self.get_model(slug)
        clean_mode = (requested_mode or "").strip().lower()
        if clean_mode in model.allowed_thinking_modes:
            return clean_mode
        return model.default_thinking_mode

    def select_model_for_task(self, task: str) -> AIModelConfig:
        clean_task = (task or "").strip().lower()
        for profile in self.list_official_profiles():
            if clean_task in profile.supported_tasks:
                return profile
        return self._models["lumo-pro"]

    def get_default_model(self) -> AIModelConfig:
        env_default = os.getenv("LUMO_DEFAULT_MODEL_SLUG", "").strip().lower()
        if env_default and env_default in self._models:
            return self._models[env_default]
        for m in self._models.values():
            if m.is_default:
                return m
        return self._models["lumo-7b-instruct"]


model_registry = ModelRegistry()
