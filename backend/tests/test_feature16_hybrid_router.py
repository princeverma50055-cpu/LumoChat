from __future__ import annotations

import pytest

from backend.app.ai.client import ai_client
from backend.app.ai.hybrid_router import (
    SmartHybridRouterEngine,
    classify_prompt_complexity,
)


def test_complexity_classifier_distinguishes_simple_vs_frontier() -> None:
    simple = classify_prompt_complexity("25% of 480 kitna hota hai?")
    complex_arch = classify_prompt_complexity(
        "Design a production-grade zero-trust distributed RAG architecture using Next.js 15, "
        "FastAPI, Neon PostgreSQL pgvector, vLLM continuous batching, and SSRF protection "
        "with a comprehensive multi-file blueprint and security audit."
    )
    assert simple.complexity_score < complex_arch.complexity_score
    assert simple.tier in ("trivial", "standard")
    assert complex_arch.tier in ("complex", "frontier")


def test_circuit_breaker_failover_and_semantic_cache() -> None:
    router = SmartHybridRouterEngine()
    prompt = "Explain FastAPI dependency injection with async PostgreSQL sessions."
    first = router.decide_route(prompt, policy="balanced")
    primary = first.primary_model

    # Trip primary circuit breaker -> must failover automatically
    router.set_circuit_state(primary, "trip")
    rerouted = router.decide_route(prompt, policy="balanced")
    assert rerouted.failover_triggered is True
    assert rerouted.selected_model != primary

    # Reset and verify semantic cache hit
    router.set_circuit_state(primary, "reset")
    router.store_semantic_cache(prompt, "balanced", primary, "Cached FastAPI DI answer.")
    cached_dec = router.decide_route(prompt, policy="balanced")
    assert cached_dec.cache_hit is True
    assert cached_dec.est_cost_savings_pct == 100.0


@pytest.mark.asyncio
async def test_hybrid_router_stream_honest_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    router = SmartHybridRouterEngine()
    events = []
    async for evt in router.route_and_stream("Design a scalable API gateway in Python"):
        events.append(evt)

    assert events[0]["event"] == "routing_decision"
    assert events[1]["event"] == "error"
    assert events[1]["data"]["code"] == "MODEL_NOT_CONFIGURED"
