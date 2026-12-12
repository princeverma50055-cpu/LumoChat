from __future__ import annotations

import json
from types import SimpleNamespace
import pytest

from app.ai.milestone1_interceptor import Milestone1StreamInterceptor
from app.ai.milestone2_agent import (
    browse_page,
    check_claims_against_sources,
    get_tools_status,
    validate_public_url_ssrf,
    web_search,
)
from app.ai.stream_persistence import format_sse_event, stream_checkpoint_store


@pytest.mark.asyncio
async def test_ssrf_blocks_private_loopback_and_metadata_urls():
    for bad in (
        "http://127.0.0.1:8000/admin",
        "http://localhost/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/router",
        "file:///etc/passwd",
        "http://user:pass@example.com/",
    ):
        ok, reason = await validate_public_url_ssrf(bad)
        assert ok is False, f"Expected SSRF block for {bad}"
        assert reason

    res = await browse_page("http://127.0.0.1/internal")
    assert res["ok"] is False
    assert res["error"].startswith("SSRF_BLOCKED")


@pytest.mark.asyncio
async def test_web_search_offline_honesty_when_searxng_unset(monkeypatch):
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    res = await web_search("latest India AI policy 2026")
    assert res["web_search_offline"] is True
    assert res["provider"] == "NOT_CONFIGURED"
    assert res["sources"] == []

    st = get_tools_status()
    assert st["web_search"]["status"] == "NOT_CONFIGURED"
    assert st["browse_page"]["status"] == "READY"


def test_claim_verification_honest_zero_source_and_grounded_checks():
    # Zero sources -> strictly NO fake numeric trust score
    empty = check_claims_against_sources("India GDP grew 8.2% in 2026.", [])
    assert empty["verified_with_sources"] is False
    assert empty["claims"] == []
    assert "Unverified" in (empty["note"] or "")

    sources = [
        {
            "index": 1,
            "title": "LUMO Release Notes",
            "url": "https://example.com/lumo",
            "domain": "example.com",
            "snippet": "LUMO Image Studio runs Cloudflare FLUX.1-schnell with 10000 daily free neurons and zero billing.",
        }
    ]
    draft = (
        "LUMO Image Studio runs Cloudflare FLUX.1-schnell with 10000 daily free neurons [1]. "
        "LUMO Image Studio charges 50000 rupees monthly with Cloudflare FLUX.1-schnell [1]. "
        "Quantum teleportation satellites launched from Mars yesterday."
    )
    rep = check_claims_against_sources(draft, sources)
    assert rep["verified_with_sources"] is True
    assert rep["counts"]["verified"] >= 1
    assert rep["counts"]["contradicted"] >= 1
    assert rep["counts"]["unverified"] >= 1


@pytest.mark.asyncio
async def test_interceptor_emits_claim_verification_on_complete(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    stream_checkpoint_store._sqlite_path = tmp_path / "m2_e2e.db"

    payload = SimpleNamespace(conversation_id="conv-m2-01", model="lumo-lite", prompt="Explain TCP handshake.")
    interceptor = Milestone1StreamInterceptor.from_payload(payload)

    async def _fake_stream():
        yield format_sse_event("token", {"delta": "TCP uses SYN, SYN-ACK, and ACK.", "model": "lumo-lite"})
        yield format_sse_event("pipeline_complete", {"finish_reason": "stop"})

    frames = [f async for f in interceptor.wrap_sse_stream(_fake_stream(), heartbeat_seconds=5.0)]
    claim_frames = [f for f in frames if "event: claim_verification" in f]
    assert len(claim_frames) == 1
    data_line = [ln[5:].strip() for ln in claim_frames[0].splitlines() if ln.startswith("data:")][0]
    parsed = json.loads(data_line)
    assert parsed["verified_with_sources"] is False
