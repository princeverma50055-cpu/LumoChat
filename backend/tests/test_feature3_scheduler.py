from __future__ import annotations

import pytest

from backend.app.ai.client import ai_client
from backend.app.ai.scheduler import BackgroundAgentScheduler


@pytest.mark.asyncio
async def test_scheduler_crud_and_honest_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    sched = BackgroundAgentScheduler(poll_interval_sec=60)

    task = sched.create_task(
        name="Morning Tech Brief",
        prompt="Summarize latest open-source LLM benchmarks.",
        mode="chat",
        interval_minutes=60,
    )
    assert len(sched.list_tasks()) == 1

    rec = await sched.execute_task(task.id)
    assert rec is not None
    assert rec.status == "MODEL_NOT_CONFIGURED"
    assert "MODEL_NOT_CONFIGURED" in (rec.error or "")

    toggled = sched.toggle_task(task.id)
    assert toggled is not None and toggled.enabled is False

    assert sched.delete_task(task.id) is True
    assert len(sched.list_tasks()) == 0
