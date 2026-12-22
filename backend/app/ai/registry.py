from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from app.ai.lumo_adapter import OFFICIAL_MODEL_ID, lumo_inference_adapter

OFFICIAL_LUMO_MODEL_IDS: Tuple[str, ...] = (OFFICIAL_MODEL_ID,)

FORBIDDEN_EXTERNAL_HOSTS = frozenset({
    "api.openai.com",
    "generativelanguage.googleapis.com",
    "api.anthropic.com",
    "api.groq.com",
    "openrouter.ai",
    "integrate.api.nvidia.com",
    "api.cloudflare.com",
    "pollinations.ai",
    "text.pollinations.ai",
    "image.pollinations.ai",
    "api.together.xyz",
    "api.cohere.ai",
    "api.mistral.ai",
    "api-inference.huggingface.co",
})

ALLOWED_LOCAL_SCHEMES = frozenset({"http", "https"})


def _validate_self_hosted_url(url: str) -> bool:
    """Block all external third-party AI inference hosts; allow only self-hosted endpoints."""
    if not url:
        return False
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme.lower() not in ALLOWED_LOCAL_SCHEMES:
            return False
        host = (parsed.hostname or "").lower()
    except Exception:
        return False
    if not host:
        return False
    for forbidden in FORBIDDEN_EXTERNAL_HOSTS:
        if host == forbidden or host.endswith(f".{forbidden}"):
            return False
    return True


def _validate_inference_url(url: str) -> bool:
    """Canonical URL validator — strictly forbids external AI providers."""
    return _validate_self_hosted_url(url)


@dataclass
class AIModelConfig:
    """Truthful specification of the single official LUMO Pro foundation model."""

    slug: str = OFFICIAL_MODEL_ID
    display_name: str = "LUMO Pro"
    provider_type: str = "local_lumo_foundation"
    base_url: str = "local://lumo-foundation"
    context_window: int = 2048
    supports_vision: bool = False
    supports_tools: bool = False
    is_default: bool = True
    power_tier: int = 1
    max_output_tokens: int = 256
    enforce_tier_output_cap: bool = True
    target_lines: int = 200
    allowed_thinking_modes: List[str] = field(default_factory=lambda: ["standard"])
    default_thinking_mode: str = "standard"
    default_temperature: float = 0.7
    default_top_p: float = 0.9
    enable_thinking: bool = False
    upstream_model_id: str = OFFICIAL_MODEL_ID
    checkpoint_mapping: str = "local://artifacts/lumo-pro"
    model_version: str = "lumo-pro-v1"
    supported_tasks: List[str] = field(default_factory=lambda: ["text_generation", "streaming_chat"])
    hardware_requirements: str = "Self-hosted CPU (tiny tests) or NVIDIA CUDA GPU (50M+ training/inference)"
    usage_limits: str = "Governed by local LUMO Pro checkpoint context window"
    unlimited_product_mode: bool = False
    supports_chunk_continuation: bool = False
    is_official_profile: bool = True
    shared_checkpoint_disclosure: str = (
        "Independent first-party LUMO Pro foundation model built from scratch by ProjectX Hub. "
        "No external third-party AI inference APIs or pretrained weights are used."
    )
    badge: str = "Self-Hosted Foundation"
    description: str = "Official self-hosted LUMO Pro foundation model (ProjectX Hub)."
    quantization: str = "none"
    license_spdx: str = "ProjectX-LUMO-FirstParty"
    commercial_use_allowed: bool = True
    is_third_party_open_weight: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def resolve_upstream_model(self) -> str:
        live = lumo_inference_adapter.get_model_metadata()
        return str(live.get("model_version") or self.model_version)

    def resolve_max_tokens(self, requested_max_tokens: Optional[int] = None) -> int:
        live = lumo_inference_adapter.get_model_metadata()
        cap = int(live.get("max_generation_length") or self.max_output_tokens)
        if requested_max_tokens is not None and requested_max_tokens > 0:
            return min(int(requested_max_tokens), cap)
        return cap

    def get_availability_status(self) -> Dict[str, Any]:
        """Report honest live runtime readiness directly from LumoInferenceEngine."""
        st = lumo_inference_adapter.get_model_status()
        meta = lumo_inference_adapter.get_model_metadata()
        return {
            "available": bool(st["available"]),
            "status": str(st["status_code"]),
            "loaded": bool(st["loaded"]),
            "trained": bool(st["trained"]),
            "checkpoint_step": st.get("checkpoint_step"),
            "checkpoint_status": str(meta.get("checkpoint_status", "not_loaded")),
            "training_status": str(meta.get("training_status", "unverified")),
            "tokenizer_version": meta.get("tokenizer_version"),
            "device": st.get("device"),
            "reason": str(st.get("detail", "")),
        }

    def to_public_dict(self) -> Dict[str, Any]:
        """Truthful public descriptor for frontend/API model status — never fabricates readiness."""
        status = self.get_availability_status()
        meta = lumo_inference_adapter.get_model_metadata()
        ctx_window = meta.get("context_window") or self.context_window
        max_gen = meta.get("max_generation_length") or self.max_output_tokens
        capabilities = list(meta.get("supported_capabilities") or [])

        return {
            "id": self.slug,
            "slug": self.slug,
            "displayName": self.display_name,
            "modelVersion": str(meta.get("model_version") or self.model_version),
            "architecture": str(meta.get("architecture") or "lumo-pro-v1"),
            "parameterCount": meta.get("parameter_count"),
            "badge": self.badge,
            "description": self.description,
            "provider_type": self.provider_type,
            "upstreamModelId": str(meta.get("model_version") or self.model_version),
            "context_window": ctx_window,
            "contextWindow": ctx_window,
            "maxOutputTokens": max_gen,
            "maxGenerationLength": max_gen,
            "tokenizerVersion": meta.get("tokenizer_version"),
            "checkpointStatus": status["checkpoint_status"],
            "trainingStatus": status["training_status"],
            "availabilityStatus": status["status"],
            "available": status["available"],
            "trained": status["trained"],
            "supportedCapabilities": capabilities,
            "supportsVision": False,
            "supportsTools": False,
            "isOfficialProfile": True,
            "isThirdPartyOpenWeight": False,
            "detail": status["reason"],
        }


class ModelRegistry:
    """Single-model registry exposing strictly the official `lumo-pro` foundation model."""

    def __init__(self) -> None:
        self._lumo_pro = AIModelConfig()
        self._models: Dict[str, AIModelConfig] = {OFFICIAL_MODEL_ID: self._lumo_pro}

    def get_model(self, slug: str) -> AIModelConfig:
        clean = (slug or "").strip().lower()
        if clean in ("", "auto", OFFICIAL_MODEL_ID):
            return self._lumo_pro
        raise ValueError(
            f"Unsupported model '{slug}'. Only the single official self-hosted model "
            f"'{OFFICIAL_MODEL_ID}' is active."
        )

    def list_models(self) -> List[AIModelConfig]:
        return [self._lumo_pro]

    def list_official_profiles(self) -> List[AIModelConfig]:
        return [self._lumo_pro]

    def list_public_profiles(self, official_only: bool = True) -> List[Dict[str, Any]]:
        _ = official_only
        return [self._lumo_pro.to_public_dict()]

    def resolve_thinking_mode(self, slug: str, requested_mode: Optional[str]) -> str:
        _ = self.get_model(slug)
        _ = requested_mode
        return "standard"

    def resolve_max_tokens(self, slug: str, requested_max_tokens: Optional[int] = None) -> int:
        return self.get_model(slug).resolve_max_tokens(requested_max_tokens)

    def select_model_for_task(self, task: str) -> AIModelConfig:
        _ = task
        return self._lumo_pro

    def get_default_model(self) -> AIModelConfig:
        return self._lumo_pro


model_registry = ModelRegistry()
TierRoutingPolicy = AIModelConfig
