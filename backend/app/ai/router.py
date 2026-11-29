from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import List


@dataclass
class RouteDecision:
    model_slug: str
    thinking_level: str
    recommended_tools: List[str] = field(default_factory=list)
    reason: str = "default"


class LumoModelRouter:
    """
    Lightweight intent and complexity router.
    Rule: An explicit user model choice ALWAYS wins; auto-routing only runs when
    requested_model is 'auto' or empty.
    """

    OFFICIAL_PROFILES = frozenset({
        "lumo-lite",
        "lumo-pro",
        "lumo-pro-ultra",
        "lumo-argon-ultra",
    })

    def route(
        self,
        prompt: str,
        requested_model: str = "auto",
        requested_thinking: str = "balanced",
        web_search_enabled: bool = False,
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

        # Explicit user choice always wins
        clean_model = (requested_model or "").strip().lower()
        if clean_model in self.OFFICIAL_PROFILES:
            return RouteDecision(
                model_slug=clean_model,
                thinking_level=requested_thinking or "balanced",
                recommended_tools=tools,
                reason="explicit_user_selection",
            )

        # Auto routing by complexity
        word_count = len(text.split())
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

        if is_deep or word_count > 120:
            return RouteDecision(
                model_slug="lumo-pro-ultra",
                thinking_level="deep",
                recommended_tools=tools,
                reason="auto_complex_reasoning",
            )
        if is_code or tools or word_count > 25:
            return RouteDecision(
                model_slug="lumo-pro",
                thinking_level="balanced",
                recommended_tools=tools,
                reason="auto_balanced_task",
            )
        return RouteDecision(
            model_slug="lumo-lite",
            thinking_level="fast",
            recommended_tools=tools,
            reason="auto_quick_query",
        )


lumo_router = LumoModelRouter()
