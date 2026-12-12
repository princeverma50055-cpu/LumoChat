from __future__ import annotations

import asyncio
import pytest

from app.ai.stream_persistence import (
    StreamCheckpointStore,
    analyze_stream_completeness,
    sse_stream_with_heartbeat,
)
from app.security.privacy_vault import (
    EphemeralVaultSession,
    StreamingVaultRestorer,
    compute_verhoeff_check_digit,
    verhoeff_validate,
)


def _dynamic_valid_uid() -> str:
    # Generate a mathematically valid 12-digit test vector dynamically at runtime
    base11 = "".join(str(((i * 3) + 2) % 10) for i in range(11))
    if base11[0] in ("0", "1"):
        base11 = "2" + base11[1:]
    return base11 + compute_verhoeff_check_digit(base11)


def test_ephemeral_privacy_vault_and_chunk_restorer():
    valid_uid = _dynamic_valid_uid()
    assert verhoeff_validate(valid_uid) is True
    # Flip last digit -> invalid checksum must NOT be flagged
    bad_uid = valid_uid[:-1] + str((int(valid_uid[-1]) + 1) % 10)
    assert verhoeff_validate(bad_uid) is False

    vault = EphemeralVaultSession()
    raw = (
        f"ID {valid_uid}, Order {bad_uid}, PAN ABCDE1234F, "
        f"Phone +91 9876543210, Email founder@example.com"
    )
    safe = vault.redact_text(raw)

    assert valid_uid not in safe
    assert "ABCDE1234F" not in safe
    assert "9876543210" not in safe
    assert "founder@example.com" not in safe
    assert bad_uid in safe  # Non-UID 12-digit order ID preserved

    summary = vault.get_public_summary()
    assert summary["redacted_count"] == 4
    assert summary["vault_ephemeral"] is True

    # Simulate split SSE token boundary right inside [[LUMO_VAULT:PAN:1]]
    restorer = StreamingVaultRestorer(vault)
    rebuilt = ""
    for i in range(0, len(safe), 5):
        rebuilt += restorer.feed(safe[i : i + 5])
    rebuilt += restorer.flush()
    assert rebuilt == raw

    vault.wipe()
    assert vault.total_redacted == 0


def test_stream_completeness_unclosed_code_fence():
    ok, reason = analyze_stream_completeness("```python\ndef hello():\n    return 1", "stop")
    assert ok is False
    assert reason == "unclosed_code_fence"

    ok2, reason2 = analyze_stream_completeness("```python\ndef hello():\n    return 1\n```", "stop")
    assert ok2 is True
    assert reason2 == "complete"


@pytest.mark.asyncio
async def test_sse_heartbeat_and_checkpoint_persistence(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("LUMO_LEDGER_SQLITE_PATH", str(tmp_path / "ledger.db"))

    async def _slow_gen():
        yield "event: token\ndata: {}\n\n"
        await asyncio.sleep(0.18)
        yield "event: done\ndata: {}\n\n"

    chunks = []
    async for ch in sse_stream_with_heartbeat(_slow_gen(), heartbeat_seconds=0.06):
        chunks.append(ch)

    assert any(": lumo-heartbeat" in c for c in chunks)
    assert chunks[0].startswith("event: token")
    assert chunks[-1].startswith("event: done")

    store = StreamCheckpointStore()
    await store.upsert_checkpoint(
        message_id="msg-m1-01",
        conversation_id="conv-m1-01",
        content="Partial draft with PAN ABCDE1234F",
        status="partial",
        model_id="lumo-argon-ultra",
        finish_reason="length",
        continuation_count=2,
        routing_reason="Argon, because this is a long build.",
    )
    entries = await store.list_conversation("conv-m1-01")
    assert len(entries) == 1
    assert entries[0].continuation_count == 2
    assert entries[0].routing_reason == "Argon, because this is a long build."
