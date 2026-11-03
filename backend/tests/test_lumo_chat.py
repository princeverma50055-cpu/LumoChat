import uuid
from datetime import datetime, timezone
import pytest

from app.models.chat import Message
from app.repositories.chat_repo import MessageRepository
from app.services.chat_service import LumoChatService, estimate_token_count

def test_token_estimator_and_auto_title():
    assert estimate_token_count("Hello world from LUMO!") >= 4

    short_title = LumoChatService._synthesize_quick_title("Build a FastAPI service")
    assert short_title == "Build a FastAPI service"

    long_prompt = "Explain the mathematical intuition behind Hierarchical Navigable Small World graphs in pgvector"
    truncated = LumoChatService._synthesize_quick_title(long_prompt)
    assert len(truncated) <= 48
    assert truncated.endswith("...")

@pytest.mark.asyncio
async def test_dag_branch_lineage_resolution():
    tenant_id = uuid.uuid4()
    conv_id = uuid.uuid4()

    # Construct a branched tree:
    # root_user (m1) -> root_assistant (m2)
    #   Branch A: m2 -> user_a (m3) -> assistant_a (m4)
    #   Branch B (edited m3): m2 -> user_b (m5) -> assistant_b (m6)
    m1 = Message(id=uuid.uuid4(), tenant_id=tenant_id, conversation_id=conv_id, parent_message_id=None, role="user", content="Hi", token_count=1, created_at=datetime.now(timezone.utc))
    m2 = Message(id=uuid.uuid4(), tenant_id=tenant_id, conversation_id=conv_id, parent_message_id=m1.id, role="assistant", content="Hello!", token_count=2, created_at=datetime.now(timezone.utc))
    m3 = Message(id=uuid.uuid4(), tenant_id=tenant_id, conversation_id=conv_id, parent_message_id=m2.id, role="user", content="Tell me about Python", token_count=4, created_at=datetime.now(timezone.utc))
    m4 = Message(id=uuid.uuid4(), tenant_id=tenant_id, conversation_id=conv_id, parent_message_id=m3.id, role="assistant", content="Python is great.", token_count=4, created_at=datetime.now(timezone.utc))
    m5 = Message(id=uuid.uuid4(), tenant_id=tenant_id, conversation_id=conv_id, parent_message_id=m2.id, role="user", content="Tell me about Rust instead", token_count=5, created_at=datetime.now(timezone.utc))
    m6 = Message(id=uuid.uuid4(), tenant_id=tenant_id, conversation_id=conv_id, parent_message_id=m5.id, role="assistant", content="Rust is memory-safe.", token_count=5, created_at=datetime.now(timezone.utc))

    class InMemoryMessageRepo(MessageRepository):
        def __init__(self):
            pass

        async def list_all_for_conversation(self, conversation_id):
            return [m1, m2, m3, m4, m5, m6]

    repo = InMemoryMessageRepo()

    # Resolve Branch A (leaf = m4)
    branch_a = await repo.resolve_branch_lineage(conv_id, leaf_message_id=m4.id)
    assert [m.id for m in branch_a] == [m1.id, m2.id, m3.id, m4.id]

    # Resolve Branch B (leaf = m6)
    branch_b = await repo.resolve_branch_lineage(conv_id, leaf_message_id=m6.id)
    assert [m.id for m in branch_b] == [m1.id, m2.id, m5.id, m6.id]
