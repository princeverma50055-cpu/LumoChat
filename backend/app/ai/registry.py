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

NVIDIA_DEFAULT_BASE_URL = "[https://integrate.api.nvidia.com/v1](https://integrate.api.nvidia.com/v1)"
NVIDIA_DEFAULT_MODEL_ID = "nvidia/nemotron-3-ultra-550b-a55b"

SHARED_DISCLOSURE = (
    "All four official LUMO tiers share NVIDIA Nemotron 3 Ultra 550B "
    "(nvidia/nemotron-3-ultra-550b-a55b) via NVIDIA OpenAI-compatible API, "
    "with multimodal vision routing and distinct tier-level token budgets, "
    "thinking depth, and seamless continuation policies."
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

APPROVED_PROVIDER_HOSTS = frozenset({
    "integrate.api.nvidia.com",
})


def _validate_inference_url(url: str) -> bool:
    """Allows approved NVIDIA NIM endpoint and self-hosted endpoints; blocks forbidden hosts."""
    if not url:
        return False
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return False
    if not host:
        return False
    if host in APPROVED_PROVIDER_HOSTS:
        return True
    for forbidden in FORBIDDEN_EXTERNAL_HOSTS:
        if host == forbidden or host.endswith(f".{forbidden}"):
            return False
    return True


def _validate_self_hosted_url(url: str) -> bool:
    """Backward-compatible alias used by legacy callers."""
    return _validate_inference_url(url)


def _parse_optional_positive_int(raw: str) -> Optional[int]:
    val = (raw or "").strip()
    if not val:
        return None
    try:
        parsed = int(val)
        return parsed if parsed > 0 else None
    except ValueError:
        return None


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
    enforce_tier_output_cap: bool = True
    target_lines: int = 1500
    allowed_thinking_modes: List[str] = field(default_factory=lambda: ["fast", "standard", "high"])
    default_thinking_mode: str = "standard"
    default_temperature: float = 1.0
    default_top_p: float = 0.95
    enable_thinking: bool = True
    upstream_model_id: str = NVIDIA_DEFAULT_MODEL_ID
    checkpoint_mapping: str = NVIDIA_DEFAULT_MODEL_ID
    model_version: str = "3.0-ultra"
    supported_tasks: List[str] = field(default_factory=lambda: ["chat", "code", "reasoning"])
    hardware_requirements: str = "NVIDIA NIM API (Server-side managed)"
    usage_limits: str = "Tier token budget enforced"
    unlimited_product_mode: bool = False
    supports_chunk_continuation: bool = False
    is_official_profile: bool = False
    shared_checkpoint_disclosure: str = SHARED_DISCLOSURE
    badge: str = "Standard"
    description: str = "LUMO AI model profile."
    quantization: str = "FP8"
    license_spdx: str = "NVIDIA-Open-Model"
    commercial_use_allowed: bool = True
    is_third_party_open_weight: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def resolve_upstream_model(self) -> str:
        if self.provider_type == "nvidia_nim":
            return os.getenv("NVIDIA_MODEL_ID", self.upstream_model_id).strip() or NVIDIA_DEFAULT_MODEL_ID
        return self.upstream_model_id or self.slug

    def resolve_max_tokens(self, requested_max_tokens: Optional[int] = None) -> Optional[int]:
        """
        Enforces aligned 4-tier LUMO output policy:
          - LUMO Lite: up to 4,096 tokens per turn (+ continuation)
          - LUMO Pro: up to 16,384 tokens per turn (+ continuation)
          - LUMO Pro Ultra: up to 32,768 tokens per turn (+ continuation)
          - LUMO Argon Ultra: No artificial LUMO tier cap (provider max + up to 12 continuations)
        """
        if self.enforce_tier_output_cap:
            if requested_max_tokens is not None and requested_max_tokens > 0:
                return min(int(requested_max_tokens), self.max_output_tokens)
            return self.max_output_tokens

        if requested_max_tokens is not None and requested_max_tokens > 0:
            return int(requested_max_tokens)
        return _parse_optional_positive_int(os.getenv("NVIDIA_ARGON_MAX_TOKENS", ""))

    def get_availability_status(self) -> Dict[str, Any]:
        """Reports honest runtime configuration status without leaking secrets."""
        if self.base_url and not _validate_inference_url(self.base_url):
            return {
                "available": False,
                "status": "SECURITY_BLOCKED",
                "reason": "Unapproved external AI provider endpoint blocked by LUMO policy.",
            }

        has_nvidia_key = bool(os.getenv("NVIDIA_API_KEY", "").strip())
        if self.provider_type == "nvidia_nim" and has_nvidia_key:
            return {
                "available": True,
                "status": "CONFIGURED",
                "provider_type": "nvidia_nim",
                "upstream_model": self.resolve_upstream_model(),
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
                "Set NVIDIA_API_KEY in backend environment variables (or configure a "
                "self-hosted inference URL) to enable LUMO inference."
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
            "upstreamModelId": self.resolve_upstream_model(),
            "context_window": self.context_window,
            "contextWindowLabel": f"{self.context_window // 1024}K context",
            "maxOutputTokens": self.max_output_tokens,
            "enforceTierOutputCap": self.enforce_tier_output_cap,
            "targetLines": self.target_lines,
            "powerTier": self.power_tier,
            "supportsVision": self.supports_vision,
            "supportsTools": self.supports_tools,
            "supportsChunkContinuation": self.supports_chunk_continuation,
            "unlimitedProductMode": self.unlimited_product_mode,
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
        nvidia_url = os.getenv("NVIDIA_API_BASE_URL", NVIDIA_DEFAULT_BASE_URL).strip() or NVIDIA_DEFAULT_BASE_URL
        nvidia_model = os.getenv("NVIDIA_MODEL_ID", NVIDIA_DEFAULT_MODEL_ID).strip() or NVIDIA_DEFAULT_MODEL_ID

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
                provider_type="nvidia_nim",
                base_url=nvidia_url,
                context_window=131072,
                supports_vision=True,
                supports_tools=True,
                is_default=False,
                power_tier=1,
                max_output_tokens=4096,
                enforce_tier_output_cap=True,
                target_lines=250,
                allowed_thinking_modes=["fast", "standard"],
                default_thinking_mode="fast",
                default_temperature=1.0,
                default_top_p=0.95,
                enable_thinking=True,
                upstream_model_id=nvidia_model,
                checkpoint_mapping=nvidia_model,
                model_version="3.0-lite",
                supported_tasks=["greetings", "quick-qa", "basic-coding", "vision", "concise-help"],
                hardware_requirements="NVIDIA NIM API (Shared Nemotron 3 Ultra 550B + Vision)",
                usage_limits="Up to 4,096 output tokens per turn with auto-continuation",
                unlimited_product_mode=False,
                supports_chunk_continuation=True,
                is_official_profile=True,
                badge="Fast • 4K tok",
                description="Fast, concise responses for everyday questions, voice talk, and quick coding (up to 4K tokens).",
            ),
            "lumo-pro": AIModelConfig(
                slug="lumo-pro",
                display_name="LUMO Pro",
                provider_type="nvidia_nim",
                base_url=nvidia_url,
                context_window=131072,
                supports_vision=True,
                supports_tools=True,
                is_default=False,
                power_tier=2,
                max_output_tokens=16384,
                enforce_tier_output_cap=True,
                target_lines=2000,
                allowed_thinking_modes=["fast", "balanced", "standard", "deep", "high"],
                default_thinking_mode="standard",
                default_temperature=1.0,
                default_top_p=0.95,
                enable_thinking=True,
                upstream_model_id=nvidia_model,
                checkpoint_mapping=nvidia_model,
                model_version="3.0-pro",
                supported_tasks=["chat", "coding", "debugging", "vision", "technical-analysis", "reasoning"],
                hardware_requirements="NVIDIA NIM API (Shared Nemotron 3 Ultra 550B + Vision)",
                usage_limits="Up to 16,384 output tokens per turn with seamless continuation",
                unlimited_product_mode=False,
                supports_chunk_continuation=True,
                is_official_profile=True,
                badge="Recommended • 16K tok",
                description="Advanced coding, debugging, vision analysis, and full-length answers (up to 16K tokens).",
            ),
            "lumo-pro-ultra": AIModelConfig(
                slug="lumo-pro-ultra",
                display_name="LUMO Pro Ultra",
                provider_type="nvidia_nim",
                base_url=nvidia_url,
                context_window=131072,
                supports_vision=True,
                supports_tools=True,
                is_default=False,
                power_tier=3,
                max_output_tokens=32768,
                enforce_tier_output_cap=True,
                target_lines=5000,
                allowed_thinking_modes=["fast", "balanced", "standard", "deep", "high"],
                default_thinking_mode="high",
                default_temperature=1.0,
                default_top_p=0.95,
                enable_thinking=True,
                upstream_model_id=nvidia_model,
                checkpoint_mapping=nvidia_model,
                model_version="3.0-pro-ultra",
                supported_tasks=["deep-reasoning", "architecture", "advanced-coding", "vision", "large-code-generation"],
                hardware_requirements="NVIDIA NIM API (Shared Nemotron 3 Ultra 550B + Vision)",
                usage_limits="Up to 32,768 output tokens per turn with multi-part continuation",
                unlimited_product_mode=False,
                supports_chunk_continuation=True,
                is_official_profile=True,
                badge="Deep • 32K tok",
                description="Complex programming, deep reasoning, and large multi-file generation (up to 32K tokens).",
            ),
            "lumo-argon-ultra": AIModelConfig(
                slug="lumo-argon-ultra",
                display_name="LUMO Argon Ultra",
                provider_type="nvidia_nim",
                base_url=nvidia_url,
                context_window=131072,
                supports_vision=True,
                supports_tools=True,
                is_default=False,
                power_tier=4,
                max_output_tokens=32768,
                enforce_tier_output_cap=False,
                target_lines=14500,
                allowed_thinking_modes=["deep", "high"],
                default_thinking_mode="high",
                default_temperature=1.0,
                default_top_p=0.95,
                enable_thinking=True,
                upstream_model_id=nvidia_model,
                checkpoint_mapping=nvidia_model,
                model_version="3.0-argon-ultra",
                supported_tasks=["multi-stage-projects", "long-form-generation", "controlled-continuation", "vision", "deep-reasoning"],
                hardware_requirements="NVIDIA NIM API (Shared Nemotron 3 Ultra 550B + Continuation)",
                usage_limits="Provider maximum output capacity + up to 12 seamless continuations",
                unlimited_product_mode=True,
                supports_chunk_continuation=True,
                is_official_profile=True,
                badge="Flagship • Max Capacity",
                description="Highest generation capacity with controlled continuation and no artificial LUMO output cap.",
            ),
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
                upstream_model_id="lumo-7b-instruct",
                checkpoint_mapping="Qwen2.5-7B-Instruct-GGUF",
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
                upstream_model_id="lumo-coder-14b",
                checkpoint_mapping="Qwen2.5-Coder-14B-Instruct",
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
                upstream_model_id="lumo-vision-7b",
                checkpoint_mapping="Qwen2.5-VL-7B-Instruct",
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
                upstream_model_id="lumo-local-llama3",
                checkpoint_mapping="Meta-Llama-3.1-8B-Instruct",
                license_spdx="Llama-3.1-Community",
                badge="Local Dev",
                description="Optional local development profile via Ollama.",
            ),
        }

        self._aliases: Dict[str, str] = {
            "lumo-max": "lumo-argon-ultra",
            "argon-ultra": "lumo-argon-ultra",
        }

    def get_model(self, slug: str) -> AIModelConfig:
        clean = (slug or "").strip().lower()
        clean = self._aliases.get(clean, clean)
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

    def resolve_max_tokens(self, slug: str, requested_max_tokens: Optional[int] = None) -> Optional[int]:
        return self.get_model(slug).resolve_max_tokens(requested_max_tokens)

    def select_model_for_task(self, task: str) -> AIModelConfig:
        clean_task = (task or "").strip().lower()
        for profile in self.list_official_profiles():
            if clean_task in profile.supported_tasks:
                return profile
        return self._models["lumo-pro"]

    def get_default_model(self) -> AIModelConfig:
        env_default = os.getenv("LUMO_DEFAULT_MODEL_SLUG", "").strip().lower()
        env_default = self._aliases.get(env_default, env_default)
        if env_default and env_default in self._models:
            return self._models[env_default]
        for m in self._models.values():
            if m.is_default:
                return m
        return self._models["lumo-7b-instruct"]


model_registry = ModelRegistry()

NVIDIA_PROVIDER_CONTEXT_WINDOW = 131072
TierRoutingPolicy = AIModelConfig
