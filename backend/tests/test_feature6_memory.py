from __future__ import annotations

import pytest

from backend.app.ai.long_term_memory import LongTermMemoryEngine


def test_memory_semantic_recall_and_deduplication() -> None:
    mem = LongTermMemoryEngine()
    m1 = mem.add_memory("u1", "My stack is Next.js 15, FastAPI, and Neon PostgreSQL", category="project")
    m2 = mem.add_memory("u1", "My stack is Next.js 15, FastAPI, and Neon PostgreSQL", category="project")
    assert m1.id == m2.id  # Deduplicated

    mem.add_memory("u1", "Always respond in concise Hinglish with complete files", category="preference", pinned=True)

    recalled = mem.recall("u1", "What database and backend stack am I using?", top_k=2)
    assert len(recalled) == 2
    block = mem.build_memory_prompt_block("u1", "backend stack")
    assert "<user_long_term_memory>" in block


@pytest.mark.asyncio
async def test_memory_deterministic_extraction() -> None:
    mem = LongTermMemoryEngine()
    res = await mem.extract_from_text("u2", "Remember that I prefer complete files without ZIP archives.")
    assert res["saved_count"] >= 1
    assert len(mem.list_memories("u2")) >= 1
