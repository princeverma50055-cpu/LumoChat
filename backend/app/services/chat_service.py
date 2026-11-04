import secrets
from datetime import datetime, timedelta, timezone
from typing import AsyncGenerator, Dict, List, Optional
from uuid import UUID
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.orchestrator import AIOrchestrator, ai_orchestrator
from app.models.chat import Conversation, Message, SharedConversation
from app.repositories.chat_repo import (
    ConversationRepository,
    MessageRepository,
    ProjectRepository,
    SharedConversationRepository,
)
from app.schemas.ai import ChatMessageInput, InferenceGenerateRequest
from app.schemas.chat import MessageSendRequest

def estimate_token_count(text: str) -> int:
    """Fast heuristic token estimator (~4 chars/token) for real-time accounting."""
    return max(1, len(text.strip()) // 4)

class LumoChatService:
    def __init__(
        self,
        session: AsyncSession,
        tenant_id: UUID,
        user_id: UUID,
        orchestrator: AIOrchestrator = ai_orchestrator,
    ):
        self.session = session
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.orchestrator = orchestrator

        self.conv_repo = ConversationRepository(session, tenant_id)
        self.msg_repo = MessageRepository(session, tenant_id)
        self.proj_repo = ProjectRepository(session, tenant_id)
        self.share_repo = SharedConversationRepository(session, tenant_id)

    async def stream_turn(
        self, conversation_id: UUID, payload: MessageSendRequest
    ) -> AsyncGenerator[Dict[str, object], None]:
        """Persists user message, streams assistant tokens via SSE, and saves the completed turn."""
        conv = await self.conv_repo.get_user_conversation(conversation_id, self.user_id)
        if conv is None:
            existing = await self.conv_repo.get_by_id(conversation_id)
            conv = await self.conv_repo.create(id=conversation_id if existing is None else None, user_id=self.user_id, title=self._synthesize_quick_title(payload.content), model_slug=payload.model_slug or "lumo-7b-instruct")
            await self.session.commit()

        # 1. Resolve active branch lineage up to parent_message_id
        prior_branch = await self.msg_repo.resolve_branch_lineage(
            conversation_id=conv.id,
            leaf_message_id=payload.parent_message_id,
        )
        effective_parent_id = (
            payload.parent_message_id
            if payload.parent_message_id is not None
            else (prior_branch[-1].id if prior_branch else None)
        )

        # 2. Persist the user message
        user_msg = await self.msg_repo.create(
            conversation_id=conv.id,
            parent_message_id=effective_parent_id,
            role="user",
            content=payload.content,
            token_count=estimate_token_count(payload.content),
        )
        await self.session.commit()

        # 3. Resolve optional Project custom system prompt
        custom_system_prompt: Optional[str] = None
        if conv.project_id:
            project = await self.proj_repo.get_by_id(conv.project_id)
            if project and project.system_prompt:
                custom_system_prompt = project.system_prompt

        history_inputs = [
            ChatMessageInput(role=m.role, content=m.content)  # type: ignore[arg-type]
            for m in prior_branch
        ]
        active_model = payload.model_slug or conv.model_slug

        inference_req = InferenceGenerateRequest(
            model_slug=active_model,
            prompt=payload.content,
            chat_history=history_inputs,
            system_prompt=custom_system_prompt,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            stream=True,
        )

        yield {
            "event": "user_message",
            "data": {"message_id": str(user_msg.id), "parent_id": str(effective_parent_id) if effective_parent_id else None},
        }

        # 4. Stream AI response and accumulate assistant content
        assistant_chunks: List[str] = []
        latency_ms = 0
        est_tokens = 1

        async for packet in self.orchestrator.stream_with_fallback(inference_req):
            if packet["event"] == "token":
                assistant_chunks.append(packet["data"]["delta"])  # type: ignore[index]
                yield packet
            elif packet["event"] == "done":
                metrics_data = packet["data"]  # type: ignore[assignment]
                latency_ms = int(metrics_data.get("total_latency_ms", 0))  # type: ignore[union-attr]
                est_tokens = int(metrics_data.get("estimated_tokens", 1))  # type: ignore[union-attr]

        full_assistant_reply = "".join(assistant_chunks)
        assistant_msg = await self.msg_repo.create(
            conversation_id=conv.id,
            parent_message_id=user_msg.id,
            role="assistant",
            content=full_assistant_reply,
            token_count=est_tokens,
            latency_ms=latency_ms,
        )

        # 5. Auto-generate title if this is the first turn and title is still "New Chat"
        if not prior_branch and conv.title == "New Chat":
            conv.title = self._synthesize_quick_title(payload.content)

        conv.updated_at = datetime.now(timezone.utc)
        await self.session.commit()

        yield {
            "event": "assistant_message",
            "data": {
                "message_id": str(assistant_msg.id),
                "parent_id": str(user_msg.id),
                "conversation_title": conv.title,
                "token_count": est_tokens,
                "latency_ms": latency_ms,
            },
        }

    async def branch_from_edited_message(
        self,
        conversation_id: UUID,
        original_message_id: UUID,
        new_content: str,
        temperature: float = 0.7,
    ) -> AsyncGenerator[Dict[str, object], None]:
        """Creates a sibling branch from an existing user message's parent without deleting history."""
        orig_msg = await self.msg_repo.get_by_id(original_message_id)
        if orig_msg is None or orig_msg.conversation_id != conversation_id:
            raise ValueError("Target message not found in conversation.")
        if orig_msg.role != "user":
            raise ValueError("Only user messages can be edited to fork a new branch.")

        branch_req = MessageSendRequest(
            content=new_content,
            parent_message_id=orig_msg.parent_message_id,
            temperature=temperature,
        )
        async for event in self.stream_turn(conversation_id, branch_req):
            yield event

    async def create_share_link(
        self, conversation_id: UUID, expires_in_hours: Optional[int] = 168
    ) -> SharedConversation:
        conv = await self.conv_repo.get_user_conversation(conversation_id, self.user_id)
        if conv is None:
            existing = await self.conv_repo.get_by_id(conversation_id)
            conv = await self.conv_repo.create(id=conversation_id if existing is None else None, user_id=self.user_id, title=self._synthesize_quick_title(payload.content), model_slug=payload.model_slug or "lumo-7b-instruct")
            await self.session.commit()

        slug = secrets.token_urlsafe(12)
        expires_at = (
            datetime.now(timezone.utc) + timedelta(hours=expires_in_hours)
            if expires_in_hours
            else None
        )
        shared = await self.share_repo.create(
            conversation_id=conv.id,
            share_slug=slug,
            expires_at=expires_at,
        )
        await self.session.commit()
        return shared

    @staticmethod
    def _synthesize_quick_title(first_prompt: str) -> str:
        cleaned = " ".join(first_prompt.strip().split())
        if len(cleaned) <= 48:
            return cleaned
        return cleaned[:45].rstrip() + "..."
