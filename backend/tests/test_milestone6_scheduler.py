from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
import pytest

from app.ai.milestone1_interceptor import Milestone1StreamInterceptor
from app.ai.stream_persistence import format_sse_event, stream_checkpoint_store
from app.scheduler.ist_scheduler import (
    PersistentISTScheduler,
    ist_scheduler,
    parse_ist_schedule,
)


def test_hinglish_and_english_ist_schedule_parser():
    assert parse_ist_schedule("Har subah 9 baje IST yeh brief") == (9, 0, "09:00 IST")
    assert parse_ist_schedule("Roz shaam 8:30 baje news bhejna") == (20, 30, "20:30 IST")
    assert parse_ist_schedule("Every day at 7:15 AM IST AI digest") == (7, 15, "07:15 IST")
    assert parse_ist_schedule("Explain Kubernetes pods in Hinglish") is None


@pytest.mark.asyncio
async def test_scheduler_persists_across_restart_and_appends_to_chat_ledger(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SEARXNG_URL", raising=False)

    sched_db = tmp_path / "m6_sched.db"
    ledger_db = tmp_path / "m6_ledger.db"
    ist_scheduler._sqlite_path = sched_db
    stream_checkpoint_store._sqlite_path = ledger_db

    # 1. Create a task due 1 minute ago
    past_due = datetime.now(timezone.utc) - timedelta(minutes=1)
    created = await ist_scheduler.create_task(
        user_id="prince",
        conversation_id="conv-m6-ist",
        prompt="Har subah 9 baje IST India AI brief",
        hour_ist=9,
        minute_ist=0,
        next_run_override_utc=past_due,
    )
    assert "IST" in created["next_run_ist"]

    # 2. Simulate Render server restart with a brand-new PersistentISTScheduler instance
    restarted = PersistentISTScheduler()
    restarted._sqlite_path = sched_db
    listed = await restarted.list_tasks(user_id="prince", conversation_id="conv-m6-ist")
    assert len(listed) == 1
    assert listed[0]["task_id"] == created["task_id"]

    # 3. Tick executes due task, appends brief to chat ledger, and advances next_run_at_utc
    tick_res = await restarted.tick_due_tasks()
    assert tick_res["executed_count"] == 1
    assert "IST" in tick_res["executed"][0]["next_run_ist"]

    chat_entries = await stream_checkpoint_store.list_conversation("conv-m6-ist")
    assert len(chat_entries) == 1
    assert "Scheduled Brief" in chat_entries[0].content


@pytest.mark.asyncio
async def test_interceptor_emits_scheduled_task_on_hinglish_prompt(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    ist_scheduler._sqlite_path = tmp_path / "m6_sse_sched.db"
    stream_checkpoint_store._sqlite_path = tmp_path / "m6_sse_ledger.db"

    payload = SimpleNamespace(
        conversation_id="conv-m6-sse",
        user_id="prince",
        model="lumo-lite",
        prompt="Har subah 9 baje IST yeh startup brief bhejna.",
    )
    interceptor = Milestone1StreamInterceptor.from_payload(payload)

    async def _fake_stream():
        yield format_sse_event("token", {"delta": "Done! Daily 9:00 AM IST brief scheduled.", "model": "lumo-lite"})
        yield format_sse_event("pipeline_complete", {"finish_reason": "stop"})

    frames = [f async for f in interceptor.wrap_sse_stream(_fake_stream(), heartbeat_seconds=5.0)]
    sched_frames = [f for f in frames if "event: scheduled_task" in f]
    assert len(sched_frames) == 1
    data_line = [ln[5:].strip() for ln in sched_frames[0].splitlines() if ln.startswith("data:")][0]
    parsed = json.loads(data_line)
    assert parsed["hour_ist"] == 9
    assert parsed["minute_ist"] == 0
    assert "IST" in parsed["next_run_ist"]
