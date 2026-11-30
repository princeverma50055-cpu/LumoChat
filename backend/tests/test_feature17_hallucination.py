from __future__ import annotations

import pytest

from backend.app.ai.client import ai_client
from backend.app.ai.hallucination_checker import (
    HallucinationCheckerEngine,
    audit_inline_citations,
    extract_atomic_claims,
)


def test_hallucination_checker_catches_numeric_year_polarity_and_orphan_citations() -> None:
    eng = HallucinationCheckerEngine()
    sources = [
        "LUMO initializes 32 database tables in 2026 and supports SSE streaming on FastAPI.",
        "The web frontend uses Next.js 15 deployed on Vercel.",
    ]
    draft = (
        "LUMO initializes 64 database tables in 2022 [1]. "
        "LUMO does not support SSE streaming on FastAPI [4]. "
        "The web frontend uses Next.js 15 deployed on Vercel [2]."
    )

    claims = extract_atomic_claims(draft)
    assert len(claims) == 3

    cite_audit = audit_inline_citations(draft, len(sources))
    assert 4 in cite_audit["orphan_citations"]

    report = eng.verify_response_sync(draft, sources)
    verdicts = [c["verdict"] for c in report["claims"]]
    assert "CONTRADICTED" in verdicts
    assert "SUPPORTED" in verdicts
    assert report["summary"]["counts"]["CONTRADICTED"] >= 2
    assert report["summary"]["trust_score"] < 60.0


@pytest.mark.asyncio
async def test_hallucination_rewrite_stream_honest_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    eng = HallucinationCheckerEngine()
    events = []
    async for evt in eng.verify_and_rewrite_stream(
        response_text="LUMO initializes 64 tables in 2022.",
        sources=["LUMO initializes 32 tables in 2026."],
        auto_rewrite=True,
    ):
        events.append(evt)

    event_names = [e["event"] for e in events]
    assert "claims_extracted" in event_names
    assert "audit_summary" in event_names
    assert events[-1]["event"] == "error"
    assert events[-1]["data"]["code"] == "MODEL_NOT_CONFIGURED"
