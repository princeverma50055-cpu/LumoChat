from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ModelEndpointHealth:
    model_slug: str
    specialty: str  # "general", "coding", "vision", "fast_draft"
    cost_per_1k_tokens_inr: float
    max_context: int
    consecutive_failures: int = 0
    circuit_state: str = "closed"  # "closed", "open", "half_open"
    opened_at_ts: float = 0.0
    ema_latency_ms: float = 180.0


@dataclass
class RoutingDecision:
    selected_model: str
    fallback_chain: List[str]
    routing_reason: str
    estimated_cost_inr: float


class SemanticCascadeModelRouter:
    """
    Routes queries to the most cost-and-latency-efficient model capable of meeting
    quality thresholds, with automatic circuit-breaker failover.
    """

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self.endpoints: Dict[str, ModelEndpointHealth] = {
            "lumo-local-llama3": ModelEndpointHealth(
                model_slug="lumo-local-llama3",
                specialty="fast_draft",
                cost_per_1k_tokens_inr=0.02,
                max_context=8192,
                ema_latency_ms=85.0,
            ),
            "lumo-7b-instruct": ModelEndpointHealth(
                model_slug="lumo-7b-instruct",
                specialty="general",
                cost_per_1k_tokens_inr=0.05,
                max_context=32768,
                ema_latency_ms=160.0,
            ),
            "lumo-coder-14b": ModelEndpointHealth(
                model_slug="lumo-coder-14b",
                specialty="coding",
                cost_per_1k_tokens_inr=0.12,
                max_context=65536,
                ema_latency_ms=260.0,
            ),
            "lumo-vision-7b": ModelEndpointHealth(
                model_slug="lumo-vision-7b",
                specialty="vision",
                cost_per_1k_tokens_inr=0.10,
                max_context=16384,
                ema_latency_ms=220.0,
            ),
        }

    def route_request(
        self,
        query: str,
        complexity_score: float = 0.50,
        has_images: bool = False,
        estimated_tokens: int = 500,
    ) -> RoutingDecision:
        now = time.time()
        self._refresh_circuit_breakers(now)

        if has_images:
            primary = "lumo-vision-7b"
            reason = "Multimodal image input detected -> routed to lumo-vision-7b."
        elif self._is_code_heavy(query) or complexity_score >= 0.72:
            primary = "lumo-coder-14b"
            reason = f"High technical/code complexity ({complexity_score:.2f}) -> routed to lumo-coder-14b."
        elif complexity_score < 0.28 and estimated_tokens <= 4096:
            primary = "lumo-local-llama3"
            reason = f"Low complexity ({complexity_score:.2f}) -> Frugal cascade to fast lumo-local-llama3."
        else:
            primary = "lumo-7b-instruct"
            reason = "Balanced analytical query -> routed to default lumo-7b-instruct."

        healthy_Order = [
            m for m in [primary, "lumo-7b-instruct", "lumo-coder-14b", "lumo-local-llama3"]
            if self.endpoints[m].circuit_state != "open"
        ]
        # Deduplicate while preserving cascade order
        chain: List[str] = []
        for m in healthy_Order:
            if m not in chain:
                chain.append(m)

        chosen = chain[0] if chain else "lumo-7b-instruct"
        ep = self.endpoints[chosen]
        est_cost = round((estimated_tokens / 1000.0) * ep.cost_per_1k_tokens_inr, 5)

        return RoutingDecision(
            selected_model=chosen,
            fallback_chain=chain[1:],
            routing_reason=reason,
            estimated_cost_inr=est_cost,
        )

    def record_outcome(self, model_slug: str, succeeded: bool, latency_ms: float) -> None:
        ep = self.endpoints.get(model_slug)
        if ep is None:
            return
        if succeeded:
            ep.consecutive_failures = 0
            ep.circuit_state = "closed"
            ep.ema_latency_ms = round(0.80 * ep.ema_latency_ms + 0.20 * latency_ms, 2)
        else:
            ep.consecutive_failures += 1
            if ep.consecutive_failures >= self.failure_threshold:
                ep.circuit_state = "open"
                ep.opened_at_ts = time.time()

    def _refresh_circuit_breakers(self, now: float) -> None:
        for ep in self.endpoints.values():
            if ep.circuit_state == "open" and (now - ep.opened_at_ts) >= self.cooldown_seconds:
                ep.circuit_state = "half_open"

    @staticmethod
    def _is_code_heavy(query: str) -> bool:
        q = query.lower()
        return any(
            k in q
            for k in ("```", "def ", "class ", "async def", "typescript", "sql", "refactor", "compile", "algorithm")
        )
