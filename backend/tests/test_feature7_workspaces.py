from __future__ import annotations

import pytest

from backend.app.ai.client import ai_client
from backend.app.ai.workspaces import ProjectWorkspaceEngine, chunk_document_text


def test_chunk_document_text_creates_overlapping_chunks() -> None:
    text = ("FastAPI Neon PostgreSQL pgvector architecture. " * 60).strip()
    chunks = chunk_document_text(text, chunk_size=400, overlap=80)
    assert len(chunks) >= 3
    assert all(len(c) <= 450 for c in chunks)


@pytest.mark.asyncio
async def test_workspace_rag_retrieval_and_honest_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    eng = ProjectWorkspaceEngine()
    ws = eng.create_workspace("u1", "LUMO Docs", system_instructions="Be concise.")
    doc = eng.add_document(
        ws.id,
        "deploy.md",
        "Render hosts the FastAPI backend and Vercel hosts the Next.js 15 frontend.",
    )
    assert doc.chunk_count >= 1

    hits = eng.search_workspace(ws.id, "Where is FastAPI hosted?", top_k=3)
    assert len(hits) == 1
    assert "Render" in hits[0]["text"]

    events = []
    async for evt in eng.ask_workspace_stream(ws.id, "Where is FastAPI hosted?"):
        events.append(evt)
    assert events[0]["event"] == "retrieved_chunks"
    assert events[1]["event"] == "error"
    assert events[1]["data"]["code"] == "MODEL_NOT_CONFIGURED"
