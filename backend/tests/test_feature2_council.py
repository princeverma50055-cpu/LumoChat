from __future__ import annotations

import pytest

from backend.app.ai.client import ai_client
from backend.app.ai.council import COUNCIL_PRESETS, MultiAgentCouncilEngine


def test_council_presets_have_lead_and_two_critics() -> None:
    for key in ("code", "architecture", "strategy"):
        assert key in COUNCIL_PRESETS
        assert COUNCIL_PRESETS[key]["lead"].id
        assert len(COUNCIL_PRESETS[key]["critics"]) == 2


@pytest.mark.asyncio
async def test_council_honest_model_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    engine = MultiAgentCouncilEngine()
    events = []
    async for evt in engine.run_stream("Build a rate limiter in FastAPI", preset="code"):
        events.append(evt)

    assert len(events) == 1
    assert events[0]["event"] == "error"
    assert events[0]["data"]["code"] == "MODEL_NOT_CONFIGURED"
