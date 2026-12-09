from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import List, Optional, Tuple

from app.ai.registry import AIModelConfig, ModelRegistry, model_registry


@dataclass
class RouteDecision:
    model_slug: str
    thinking_level: str
    recommended_tools: List[str] = field(default_factory=list)
    reason: str = "default"
    upstream_model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    provider_type: str = "nvidia_nim"
    max_output_tokens: Optional[int] = 4096
    enforce_tier_output_cap: bool = True
    target_lines: int = 1500
    enable_thinking: bool = True
    temperature: float = 1.0
    top_p: float = 0.95
    supports_continuation: bool = False


class LumoModelRouter:
    """
    Centralized LUMO model router across all four tiers sharing NVIDIA Nemotron 3 Ultra 550B.
    Rule: An explicit user model choice ALWAYS wins; auto-routing only runs when
    requested_model is 'auto' or empty.
    """

    OFFICIAL_PROFILES = frozenset({
        "lumo-lite",
        "lumo-pro",
        "lumo-pro-ultra",
        "lumo-argon-ultra",
    })

    MODEL_ALIASES = {
        "lumo-max": "lumo-argon-ultra",
        "argon-ultra": "lumo-argon-ultra",
    }

    def __init__(self, registry: ModelRegistry = model_registry) -> None:
        self.registry = registry

    def normalize_tier_slug(self, requested_model: Optional[str]) -> str:
        clean = (requested_model or "").strip().lower()
        return self.MODEL_ALIASES.get(clean, clean)

    def resolve_tier_policy(
        self,
        model_slug: str,
        requested_thinking: Optional[str] = None,
        requested_max_tokens: Optional[int] = None,
    ) -> Tuple[AIModelConfig, RouteDecision]:
        model = self.registry.get_model(model_slug)
        thinking = self.registry.resolve_thinking_mode(model.slug, requested_thinking)
        token_budget = model.resolve_max_tokens(requested_max_tokens)
        decision = RouteDecision(
            model_slug=model.slug,
            thinking_level=thinking,
            reason="tier_policy_resolved",
            upstream_model=model.resolve_upstream_model(),
            provider_type=model.provider_type,
            max_output_tokens=token_budget,
            enforce_tier_output_cap=model.enforce_tier_output_cap,
            target_lines=model.target_lines,
            enable_thinking=bool(getattr(model, "enable_thinking", True)),
            temperature=float(getattr(model, "default_temperature", 1.0)),
            top_p=float(getattr(model, "default_top_p", 0.95)),
            supports_continuation=bool(
                getattr(model, "unlimited_product_mode", False)
                and getattr(model, "supports_chunk_continuation", False)
            ),
        )
        return model, decision

    def route(
        self,
        prompt: str,
        requested_model: str = "auto",
        requested_thinking: str = "standard",
        web_search_enabled: bool = False,
        requested_max_tokens: Optional[int] = None,
    ) -> RouteDecision:
        text = (prompt or "").strip()
        low = text.lower()
        tools: List[str] = []

        if web_search_enabled or re.search(r"\b(latest|today|current|news|price|weather|2026)\b", low):
            tools.append("web_search")
        if re.search(r"https?://\S+", text):
            tools.append("fetch_url")
        if re.search(r"\d+\s*[\+\-\*/%]\s*\d+|\d+\s*%\s*of\s*\d+", low):
            tools.append("calculator")
        if re.search(r"\b(km|miles|kg|lb|celsius|fahrenheit)\s+(to|in)\b", low):
            tools.append("unit_convert")

        clean_model = self.normalize_tier_slug(requested_model)
        if clean_model in self.OFFICIAL_PROFILES:
            _, decision = self.resolve_tier_policy(
                clean_model,
                requested_thinking=requested_thinking,
                requested_max_tokens=requested_max_tokens,
            )
            decision.recommended_tools = tools
            decision.reason = "explicit_user_selection"
            return decision

        word_count = len(text.split())
        is_argon = bool(
            re.search(
                r"\b(entire codebase|full production app|multi-file system|10000 lines|5000\+ lines|comprehensive book|exhaustive blueprint)\b",
                low,
            )
        )
        is_deep = bool(
            re.search(
                r"\b(architecture|design|refactor|security audit|distributed|proof|theorem|compare|benchmark|multi-file)\b",
                low,
            )
        )
        is_code = bool(
            re.search(
                r"\b(python|typescript|javascript|react|fastapi|sql|docker|kubernetes|algorithm|debug|code)\b",
                low,
            )
        )

        if is_argon or word_count > 350:
            chosen_slug, chosen_think, reason = "lumo-argon-ultra", "high", "auto_flagship_long_generation"
        elif is_deep or word_count > 120:
            chosen_slug, chosen_think, reason = "lumo-pro-ultra", "high", "auto_complex_reasoning"
        elif is_code or tools or word_count > 25:
            chosen_slug, chosen_think, reason = "lumo-pro", "standard", "auto_balanced_task"
        else:
            chosen_slug, chosen_think, reason = "lumo-lite", "fast", "auto_quick_query"

        _, decision = self.resolve_tier_policy(
            chosen_slug,
            requested_thinking=chosen_think,
            requested_max_tokens=requested_max_tokens,
        )
        decision.recommended_tools = tools
        decision.reason = reason
        return decision


lumo_router = LumoModelRouter()
