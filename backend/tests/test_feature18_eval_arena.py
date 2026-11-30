from __future__ import annotations

import pytest

from backend.app.ai.client import ai_client
from backend.app.ai.eval_arena import (
    EvalRubric,
    ModelEvalArenaEngine,
    compute_elo_update,
    evaluate_response_with_rubric,
)


def test_elo_update_and_leaderboard_ranking() -> None:
    new_a, new_b, da, db = compute_elo_update(1200.0, 1200.0, "a_wins")
    assert new_a == 1216.0
    assert new_b == 1184.0
    assert da == 16.0 and db == -16.0

    arena = ModelEvalArenaEngine()
    res = arena.record_vote("lumo-pro-ultra", "lumo-lite", "a_wins", prompt_preview="SQL fix")
    assert res["leaderboard"][0]["slug"] == "lumo-pro-ultra"
    assert res["leaderboard"][0]["wins"] == 1


def test_deterministic_rubric_scorer() -> None:
    rubric = EvalRubric(
        must_contain=["FastAPI", "PostgreSQL"],
        must_not_contain=["MongoDB"],
        require_json=True,
    )
    good = '```json\n{"backend": "FastAPI", "database": "PostgreSQL"}\n```'
    bad = "Use MongoDB with Express."

    res_good = evaluate_response_with_rubric(good, rubric)
    res_bad = evaluate_response_with_rubric(bad, rubric)
    assert res_good["all_passed"] is True
    assert res_good["overall_score"] > res_bad["overall_score"]


@pytest.mark.asyncio
async def test_arena_battle_honest_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    arena = ModelEvalArenaEngine()
    events = []
    async for evt in arena.stream_arena_battle("Compare FastAPI vs Flask", ["lumo-lite", "lumo-pro"]):
        events.append(evt)
    assert events[0]["event"] == "error"
    assert events[0]["data"]["code"] == "MODEL_NOT_CONFIGURED"
