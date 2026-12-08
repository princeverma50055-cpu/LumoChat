from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from typing import Any, Dict, List, Optional

DEFAULT_MODEL_SLUG = "lumo-pro"

# Legacy / convenience aliases -> canonical LUMO model slug
MODEL_ALIASES: Dict[str, str] = {
    "auto": "lumo-pro",
    "default": "lumo-pro",
    "lite": "lumo-lite",
    "fast": "lumo-lite",
    "lumo-fast": "lumo-lite",
    "pro": "lumo-pro",
    "balanced": "lumo-pro",
    "ultra": "lumo-pro-ultra",
    "deep": "lumo-pro-ultra",
    "max": "lumo-max",
    "flagship": "lumo-max",
    "lumo-argon-ultra": "lumo-max",
    "argon-ultra": "lumo-max",
}


@dataclass(frozen=True)
class ModelProfile:
    id: str
    display_name: str
    tier: str
    badge: str
    description: str
    context_window: int
    max_output_tokens: int
    default_thinking_mode: str
    allowed_thinking_modes: List[str] = field(default_factory=list)
    supports_vision: bool = True
    supports_tools: bool = True
    supports_streaming: bool = True
    # Provider-specific upstream model IDs (overridable via env vars)
    upstream_map: Dict[str, str] = field(default_factory=dict)
    est_cost_per_1m_input_usd: float = 0.0
    est_cost_per_1m_output_usd: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["slug"] = self.id
        data["displayName"] = self.display_name
        data["maxOutputTokens"] = self.max_output_tokens
        data["allowedThinkingModes"] = list(self.allowed_thinking_modes)
        return data


LUMO_OFFICIAL_MODELS: List[ModelProfile] = [
    ModelProfile(
        id="lumo-lite",
        display_name="LUMO Lite",
        tier="lite",
        badge="Fast",
        description="Ultra-low-latency model for quick everyday answers, summaries, and Hinglish chat.",
        context_window=131072,
        max_output_tokens=8192,
        default_thinking_mode="fast",
        allowed_thinking_modes=["fast", "balanced"],
        supports_vision=True,
        supports_tools=True,
        upstream_map={
            "google": "gemini-3.5-flash-lite",
            "groq": "openai/gpt-oss-20b",
            "openrouter": "openrouter/free",
            "vllm": "lumo-lite",
            "llamacpp": "lumo-lite",
            "ollama": "qwen2.5:7b",
            "openai": "gemini-3.5-flash-lite",
        },
        est_cost_per_1m_input_usd=0.0,
        est_cost_per_1m_output_usd=0.0,
    ),
    ModelProfile(
        id="lumo-pro",
        display_name="LUMO Pro",
        tier="pro",
        badge="Balanced",
        description="Balanced flagship for coding, long-form writing, Hinglish, and multimodal vision.",
        context_window=1048576,
        max_output_tokens=16384,
        default_thinking_mode="balanced",
        allowed_thinking_modes=["fast", "balanced", "deep"],
        supports_vision=True,
        supports_tools=True,
        upstream_map={
            "google": "gemini-3.8-flash",
            "groq": "qwen/qwen3.8-27b",
            "openrouter": "openrouter/free",
            "vllm": "lumo-pro",
            "llamacpp": "lumo-pro",
            "ollama": "qwen2.5-coder:14b",
            "openai": "gemini-3.8-flash",
        },
        est_cost_per_1m_input_usd=0.0,
        est_cost_per_1m_output_usd=0.0,
    ),
    ModelProfile(
        id="lumo-pro-ultra",
        display_name="LUMO Pro Ultra",
        tier="ultra",
        badge="Deep",
        description="Extended multi-step reasoning for full-stack architecture, repo audits, and AI Council.",
        context_window=1048576,
        max_output_tokens=32768,
        default_thinking_mode="deep",
        allowed_thinking_modes=["balanced", "deep", "high"],
        supports_vision=True,
        supports_tools=True,
        upstream_map={
            "google": "gemini-4-hydrogen",
            "groq": "openai/gpt-oss-120b",
            "openrouter": "openrouter/free",
            "vllm": "lumo-pro-ultra",
            "llamacpp": "lumo-pro-ultra",
            "ollama": "qwen2.5-coder:32b",
            "openai": "gemini-4-hydrogen",
        },
        est_cost_per_1m_input_usd=0.0,
        est_cost_per_1m_output_usd=0.0,
    ),
    ModelProfile(
        id="lumo-max",
        display_name="LUMO Max",
        tier="max",
        badge="Flagship",
        description="Maximum-precision long-form synthesis, deep research, and complex systems engineering.",
        context_window=1048576,
        max_output_tokens=65536,
        default_thinking_mode="high",
        allowed_thinking_modes=["deep", "high"],
        supports_vision=True,
        supports_tools=True,
        upstream_map={
            "google": "gemini-4-neon",
            "groq": "openai/gpt-oss-120b",
            "openrouter": "openrouter/free",
            "vllm": "lumo-max",
            "llamacpp": "lumo-max",
            "ollama": "llama3.3:70b",
            "openai": "gemini-4-neon",
        },
        est_cost_per_1m_input_usd=0.0,
        est_cost_per_1m_output_usd=0.0,
    ),
]

MODEL_REGISTRY: Dict[str, ModelProfile] = {m.id: m for m in LUMO_OFFICIAL_MODELS}
OFFICIAL_MODELS = MODEL_REGISTRY

# Per-tier environment overrides (highest precedence)
_TIER_ENV_KEYS: Dict[str, str] = {
    "lumo-lite": "LUMO_MODEL_MAP_LITE",
    "lumo-pro": "LUMO_MODEL_MAP_PRO",
    "lumo-pro-ultra": "LUMO_MODEL_MAP_ULTRA",
    "lumo-max": "LUMO_MODEL_MAP_MAX",
}

_PROVIDER_TIER_ENV_PREFIX: Dict[str, str] = {
    "google": "LUMO_GOOGLE_MODEL",
    "groq": "LUMO_GROQ_MODEL",
    "openrouter": "LUMO_OPENROUTER_MODEL",
    "custom": "LUMO_CUSTOM_MODEL",
}


def normalize_model_slug(slug: Optional[str]) -> str:
    raw = (slug or "").strip().lower()
    if not raw:
        return DEFAULT_MODEL_SLUG
    if raw in MODEL_REGISTRY:
        return raw
    if raw in MODEL_ALIASES:
        return MODEL_ALIASES[raw]
    # Preserve explicit provider model IDs (e.g. "gemini-3.8-flash" or "openai/gpt-oss-120b")
    return raw


def get_model_profile(slug: Optional[str]) -> ModelProfile:
    canonical = normalize_model_slug(slug)
    return MODEL_REGISTRY.get(canonical, MODEL_REGISTRY[DEFAULT_MODEL_SLUG])


def list_model_profiles() -> List[Dict[str, Any]]:
    return [m.to_dict() for m in LUMO_OFFICIAL_MODELS]


def resolve_upstream_model(slug: Optional[str], provider_name: str) -> str:
    """
    Translates a LUMO canonical slug (e.g. `lumo-pro`) into the exact upstream model ID
    for the active provider (`google`, `groq`, `openrouter`, `vllm`, `ollama`, `llamacpp`).
    """
    raw = (slug or "").strip()
    canonical = normalize_model_slug(raw)
    prov = (provider_name or "openai").strip().lower()

    # If the caller explicitly passed a non-LUMO upstream ID, pass it through unchanged
    if raw and canonical not in MODEL_REGISTRY and not raw.lower().startswith("lumo-"):
        return raw

    profile = get_model_profile(canonical)
    tier_suffix = profile.tier.upper()

    # 1. Provider + Tier specific env override (e.g. LUMO_GOOGLE_MODEL_PRO=gemini-3.8-flash)
    prefix = _PROVIDER_TIER_ENV_PREFIX.get(prov)
    if prefix:
        env_val = os.getenv(f"{prefix}_{tier_suffix}", "").strip()
        if env_val:
            return env_val
        env_default = os.getenv(prefix, "").strip()
        if env_default:
            return env_default

    # 2. Global tier override (e.g. LUMO_MODEL_MAP_PRO=qwen2.5-coder:14b)
    global_tier_key = _TIER_ENV_KEYS.get(profile.id)
    if global_tier_key:
        global_val = os.getenv(global_tier_key, "").strip()
        if global_val:
            return global_val

    # 3. Single custom default model override for self-hosted servers
    if prov in ("custom", "vllm", "ollama", "llamacpp", "openai"):
        custom_default = os.getenv("LUMO_INFERENCE_MODEL", "").strip()
        if custom_default:
            return custom_default

    # 4. Built-in verified provider mapping
    return profile.upstream_map.get(prov) or profile.upstream_map.get("openai") or profile.id


def resolve_reasoning_effort(thinking_mode: Optional[str], provider_name: str) -> Optional[str]:
    """Maps LUMO thinking modes to OpenAI-compatible `reasoning_effort` safely."""
    mode = (thinking_mode or "").strip().lower()
    prov = (provider_name or "").strip().lower()
    if prov not in ("google", "groq", "openai"):
        return None
    if mode in ("fast", "low", "instant"):
        return "low"
    if mode in ("balanced", "standard", "medium"):
        return "medium"
    if mode in ("deep", "high", "max"):
        return "high"
    return None


def get_registry_summary() -> Dict[str, Any]:
    return {
        "default_model": DEFAULT_MODEL_SLUG,
        "count": len(LUMO_OFFICIAL_MODELS),
        "aliases": dict(MODEL_ALIASES),
        "models": list_model_profiles(),
    }
