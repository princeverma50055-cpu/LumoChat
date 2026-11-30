from __future__ import annotations

import pytest

from backend.app.ai.chat_branching import ChatBranchingEngine
from backend.app.ai.client import ai_client


def test_chat_branching_fork_preserves_history_and_compares_lca() -> None:
    eng = ChatBranchingEngine()
    tree = eng.create_tree("u1", "Architecture Debate")
    u1 = eng.append_node(tree.id, tree.root_id, "user", "Use PostgreSQL or MongoDB?")
    a1 = eng.append_node(tree.id, u1.id, "assistant", "PostgreSQL with pgvector is best.")

    # Non-destructive fork of u1
    u2 = eng.fork_from_node(tree.id, u1.id, "Use Neon PostgreSQL or SQLite?", branch_label="sqlite-alt")
    a2 = eng.append_node(tree.id, u2.id, "assistant", "Neon PostgreSQL scales better for cloud.")

    view = eng.serialize_tree_view(tree.id)
    assert view["tree"]["branch_count"] == 2
    assert len(view["leaves"]) == 2

    diff = eng.compare_branches(tree.id, a1.id, a2.id)
    assert diff["lca_node"]["id"] == tree.root_id
    assert len(diff["branch_a_messages"]) == 2
    assert len(diff["branch_b_messages"]) == 2

    mermaid = eng.export_mermaid(tree.id)
    assert "graph TD" in mermaid


@pytest.mark.asyncio
async def test_branch_stream_saves_user_node_when_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    eng = ChatBranchingEngine()
    tree = eng.create_tree("u1", "Test Tree")

    events = []
    async for evt in eng.stream_branch_reply(tree.id, tree.root_id, "Hello LUMO"):
        events.append(evt)

    assert events[0]["event"] == "user_node_created"
    assert events[1]["event"] == "error"
    assert events[1]["data"]["code"] == "MODEL_NOT_CONFIGURED"
