from __future__ import annotations

import pytest

from backend.app.ai.deep_research import (
    DeepResearchEngine,
    canonicalize_url,
    clean_html_to_text,
    score_source_relevance,
)
from backend.app.search.engine import lumo_search_engine


def test_canonicalize_url_strips_tracking_and_www() -> None:
    u1 = canonicalize_url("https://www.Example.com/post/?utm_source=x&id=42#top")
    u2 = canonicalize_url("https://example.com/post?id=42")
    assert u1 == u2


def test_clean_html_strips_scripts_and_control_tokens() -> None:
    raw = (
        "<html><head><script>alert(1)</script></head>"
        "<body><nav>Menu</nav><main>Hello <|im_start|> LUMO Research</main></body></html>"
    )
    cleaned = clean_html_to_text(raw)
    assert "alert" not in cleaned
    assert "Menu" not in cleaned
    assert "<|im_start|>" not in cleaned
    assert "LUMO Research" in cleaned


def test_score_source_relevance_ranks_matching_content_higher() -> None:
    high = score_source_relevance(
        "pgvector hybrid search performance",
        "pgvector hybrid search benchmark",
        "pgvector hybrid search performance benchmarks " * 40,
    )
    low = score_source_relevance(
        "pgvector hybrid search performance",
        "Cooking recipes",
        "Fresh tomato soup recipe",
    )
    assert high > low


@pytest.mark.asyncio
async def test_deep_research_honest_search_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lumo_search_engine, "searxng_url", "")
    engine = DeepResearchEngine()
    events = []
    async for evt in engine.run_stream("Compare vLLM and llama.cpp"):
        events.append(evt)

    assert len(events) == 1
    assert events[0]["event"] == "error"
    assert events[0]["data"]["code"] == "SEARCH_NOT_CONFIGURED"
