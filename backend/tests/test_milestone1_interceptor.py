from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
import pytest

from app.ai.milestone1_interceptor import Milestone1StreamInterceptor
from app.ai.stream_persistence import format_sse_event, stream_checkpoint_store
from app.security.privacy_vault import compute_verhoeff_check_digit


def _runtime_uid() -> str:
    base = "".join(str(((i * 7) + 3) % 10) for i in range(11))
    if base[0] in ("0", "1"):
        base = "3" + base[1:]
    return base + compute_verhoeff_check_digit(base)


@pytest.mark.asyncio
async def test_m1_interceptor_vault_split_tokens_seam_and_ledger(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("LUMO_LEDGER_SQLITE_PATH", str(tmp_path / "m1_e2e.db"))
    stream_checkpoint_store._sqlite_path = tmp_path / "m1_e2e.db"

    uid = _runtime_uid()
    payload = SimpleNamespace(
        conversation_id="conv-m1-e2e",
        model="lumo-lite",
        prompt=f"Check PAN ABCDE1234F and ID {uid} for email dev@example.com",
    )

    interceptor = Milestone1StreamInterceptor.from_payload(payload)
    # Upstream LLM payload MUST NOT contain raw PII
    assert "ABCDE1234F" not in payload.prompt
    assert uid not in payload.prompt
    assert "dev@example.com" not in payload.prompt

    # Find generated tokens to simulate split-chunk LLM echoing
    redacted_prompt = payload.prompt

    async def _fake_upstream_sse():
        yield format_sse_event(
            "pipeline_routing",
            {"switched": True, "display_name": "Argon", "reason": "this is a long build"},
        )
        # Split redacted prompt across tiny 4-char SSE tokens to test cross-chunk detokenization
        for i in range(0, len(redacted_prompt), 4):
            yield format_sse_event("token", {"delta": redacted_prompt[i : i + 4], "model": "lumo-argon"})
        yield format_sse_event("continuation", {"part": 2})
        yield format_sse_event("token", {"delta": "Continued part 2 cleanly.", "model": "lumo-argon"})
        await asyncio.sleep(0.08)
        yield format_sse_event("pipeline_complete", {"finish_reason": "stop"})

    frames = []
    async for chunk in interceptor.wrap_sse_stream(_fake_upstream_sse(), heartbeat_seconds=0.04):
        frames.append(chunk)

    assert any(": lumo-heartbeat" in f for f in frames)
    assert any("event: pipeline_firewall" in f for f in frames)

    # Verify user stream restored exact PII seamlessly across chunk splits
    restored_text = ""
    routing_line = None
    for f in frames:
        if "event: token" in f:
            data_line = [ln[5:].strip() for ln in f.splitlines() if ln.startswith("data:")][0]
            restored_text += json.loads(data_line)["delta"]
        if "event: pipeline_routing" in f:
            data_line = [ln[5:].strip() for ln in f.splitlines() if ln.startswith("data:")][0]
            routing_line = json.loads(data_line).get("routing_reason_line")

    assert "ABCDE1234F" in restored_text
    assert uid in restored_text
    assert "dev@example.com" in restored_text
    assert routing_line == "Argon, because this is a long build."

    # Verify Postgres/SQLite ledger saved REDACTED content (zero raw PII stored) + continuation seam
    entries = await stream_checkpoint_store.list_conversation("conv-m1-e2e")
    assert len(entries) == 1
    assert "ABCDE1234F" not in entries[0].content
    assert uid not in entries[0].content
    assert "<!--LUMO_PART_SEAM:2-->" in entries[0].content
    assert entries[0].continuation_count == 1
    assert interceptor.vault.total_redacted == 0  # Wiped after stream
