from __future__ import annotations

import json
from types import SimpleNamespace
import pytest

from app.ai.milestone1_interceptor import Milestone1StreamInterceptor
from app.ai.stream_persistence import format_sse_event, stream_checkpoint_store
from app.memory.unified_pgvector_memory import UnifiedPgVectorMemoryStore, unified_memory_store
from app.security.privacy_vault import compute_verhoeff_check_digit


def _runtime_uid() -> str:
    base = "".join(str(((i * 5) + 4) % 10) for i in range(11))
    if base[0] in ("0", "1"):
        base = "4" + base[1:]
    return base + compute_verhoeff_check_digit(base)


@pytest.mark.asyncio
async def test_pgvector_memory_pii_barrier_pin_consent_and_hinglish_forget(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    store = UnifiedPgVectorMemoryStore()
    store._sqlite_path = tmp_path / "m3_mem.db"

    uid = _runtime_uid()
    # 1. Hard PII & secret barrier — NEVER stored in pgvector
    for forbidden in (
        f"My UID is {uid}",
        "My PAN card is ABCDE1234F",
        "My phone is +91 9876543210",
        "My password is SuperSecret123!",
        "Store token cfut_dSq3L1nzS3FuwF0LVGPyu3P6cYZLVr4deaqHPvOy5c50e073",
        "Already vaulted [[LUMO_VAULT:PAN:1]]",
    ):
        res = await store.save_memory(content=forbidden, user_id="prince")
        assert res["saved"] is False
        assert res["rejected_reason"] == "PII_OR_SECRET_BLOCKED"

    # 2. Save benign personal preferences, projects, and private people notes
    r1 = await store.save_memory(
        content="Always code in TypeScript and don't use bullet walls.",
        user_id="prince",
        category="correction",
        pinned=True,
    )
    r2 = await store.save_memory(
        content="My CA is Sharma ji for ProjectX Hub GST filings.",
        user_id="prince",
        category="people",
    )
    assert r1["saved"] is True and r2["saved"] is True

    # 3. Semantic + pinned recall
    recalled = await store.recall_memories(query="Write a TypeScript component for GST", user_id="prince")
    assert len(recalled) >= 2
    assert recalled[0].pinned is True  # Pinned memory prioritized

    # 4. Hinglish topic forget command ("GST / CA wala note bhool jao")
    matched, deleted = await store.forget_by_command("Sharma ji CA bhool jao", user_id="prince")
    assert matched is True
    assert len(deleted) == 1
    assert "Sharma" in deleted[0]["content"]

    # 5. Consent toggle OFF pauses recall & new saves
    await store.set_consent("prince", False)
    assert await store.get_consent("prince") is False
    blocked_save = await store.save_memory(content="Prefer dark mode", user_id="prince")
    assert blocked_save["saved"] is False
    assert blocked_save["rejected_reason"] == "CONSENT_DISABLED"
    assert await store.recall_memories(query="TypeScript", user_id="prince") == []


@pytest.mark.asyncio
async def test_interceptor_emits_pipeline_memory_and_injects_context(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    stream_checkpoint_store._sqlite_path = tmp_path / "m3_ledger.db"
    unified_memory_store._sqlite_path = tmp_path / "m3_live_mem.db"

    await unified_memory_store.save_memory(
        content="Code in TypeScript and reply in concise Hinglish.",
        user_id="user-m3",
        category="correction",
        pinned=True,
    )

    payload = SimpleNamespace(
        conversation_id="conv-m3-live",
        user_id="user-m3",
        model="lumo-lite",
        prompt="Build a Next.js button component.",
    )
    interceptor = Milestone1StreamInterceptor.from_payload(payload)

    async def _fake_stream():
        yield format_sse_event("token", {"delta": "Here is your TypeScript button.", "model": "lumo-lite"})
        yield format_sse_event("pipeline_complete", {"finish_reason": "stop"})

    frames = [f async for f in interceptor.wrap_sse_stream(_fake_stream(), heartbeat_seconds=5.0)]
    mem_frames = [f for f in frames if "event: pipeline_memory" in f]
    assert len(mem_frames) == 1
    data_line = [ln[5:].strip() for ln in mem_frames[0].splitlines() if ln.startswith("data:")][0]
    parsed = json.loads(data_line)
    assert parsed["memories_used"] == 1
    assert "TypeScript" in parsed["memories"][0]["content"]
    assert "[USER PERSONAL MEMORY" in payload.prompt
