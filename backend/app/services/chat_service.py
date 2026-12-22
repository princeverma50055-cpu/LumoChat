from __future__ import annotations

import logging
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import AsyncGenerator, Dict, List, Optional
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.lumo_adapter import (
    OFFICIAL_MODEL_ID,
    LumoBackendInferenceAdapter,
    LumoInferenceUnavailableError,
    lumo_inference_adapter,
)
from app.ai.registry import model_registry
from app.ai.telemetry import usage_tracker
from app.models.chat import SharedConversation
from app.repositories.chat_repo import (
    ConversationRepository,
    MessageRepository,
    ProjectRepository,
    SharedConversationRepository,
)
from app.schemas.chat import MessageSendRequest
from app.security.ai_guardrails import ai_guardrails

logger = logging.getLogger("lumo.services.chat")

DEFAULT_SYSTEM_PROMPT = "You are LUMO Pro, an independent self-hosted AI assistant built by ProjectX Hub."


def estimate_token_count(text: str) -> int:
    return max(1, len(text.strip()) // 4)


class LumoChatService:
    """Conversation persistence and self-hosted LUMO Pro streaming orchestration."""

    def __init__(
        self,
        session: AsyncSession,
        tenant_id: UUID,
        user_id: UUID,
        adapter: LumoBackendInferenceAdapter = lumo_inference_adapter,
    ) -> None:
        self.session = session
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.adapter = adapter

        self.conv_repo = ConversationRepository(session, tenant_id)
        self.msg_repo = MessageRepository(session, tenant_id)
        self.proj_repo = ProjectRepository(session, tenant_id)
        self.share_repo = SharedConversationRepository(session, tenant_id)

    async def stream_turn(
        self,
        conversation_id: UUID,
        payload: MessageSendRequest,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, object], None]:
        req_id = request_id or f"chat-{uuid.uuid4().hex[:12]}"

        # 1. Validate single official model identifier
        model_cfg = model_registry.get_model(payload.model_slug or OFFICIAL_MODEL_ID)

        # 2. Input security guardrails
        input_scan = ai_guardrails.validate_input(payload.content, str(self.user_id))
        if not input_scan.allowed:
            yield {
                "event": "error",
                "data": {
                    "status_code": "SECURITY_BLOCKED",
                    "error": input_scan.blocked_reason or "Blocked by LUMO Security Guardrails.",
                    "security_scan": input_scan.model_dump() if hasattr(input_scan, "model_dump") else {},
                    "request_id": req_id,
                },
            }
            return

        sanitized_prompt = input_scan.sanitized_text or payload.content

        # 3. Load or initialize conversation owned by current user
        conv = await self.conv_repo.get_user_conversation(conversation_id, self.user_id)
        if conv is None:
            existing = await self.conv_repo.get_by_id(conversation_id)
            conv = await self.conv_repo.create(
                id=conversation_id if existing is None else None,
                user_id=self.user_id,
                title=self._synthesize_quick_title(sanitized_prompt),
                model_slug=OFFICIAL_MODEL_ID,
            )
            await self.session.commit()

        prior_branch = await self.msg_repo.resolve_branch_lineage(
            conversation_id=conv.id,
            leaf_message_id=payload.parent_message_id,
        )
        effective_parent_id = (
            payload.parent_message_id
            if payload.parent_message_id is not None
            else (prior_branch[-1].id if prior_branch else None)
        )

        # 4. Persist user message cleanly in DB (MEMORY layer stays independent of BRAIN status)
        user_msg = await self.msg_repo.create(
            conversation_id=conv.id,
            parent_message_id=effective_parent_id,
            role="user",
            content=sanitized_prompt,
            token_count=estimate_token_count(sanitized_prompt),
        )
        await self.session.commit()

        # 5. Assemble conversation context & optional project system instructions
        system_prompt = DEFAULT_SYSTEM_PROMPT
        if conv.project_id:
            project = await self.proj_repo.get_by_id(conv.project_id)
            if project and project.system_prompt:
                system_prompt = project.system_prompt.strip()

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for m in prior_branch[-16:]:
            role = m.role if m.role in {"system", "user", "assistant"} else "user"
            if m.content and m.content.strip():
                messages.append({"role": role, "content": m.content})
        messages.append({"role": "user", "content": sanitized_prompt})

        yield {
            "event": "user_message",
            "data": {
                "message_id": str(user_msg.id),
                "parent_id": str(effective_parent_id) if effective_parent_id else None,
                "request_id": req_id,
            },
        }

        # 6. Stream strictly from our self-hosted LUMO Pro foundation model
        assistant_chunks: List[str] = []
        latency_ms = 0
        prompt_tokens = 0
        completion_tokens = 0
        finish_reason = "stop"
        model_version = model_cfg.model_version
        max_tokens = model_cfg.resolve_max_tokens(payload.max_tokens)

        try:
            async for packet in self.adapter.generate_stream(
                messages=messages,
                request_id=req_id,
                max_tokens=max_tokens,
                temperature=payload.temperature,
            ):
                ev_name = packet["event"]
                if ev_name == "token":
                    delta = str(packet["data"].get("delta") or "")  # type: ignore[union-attr]
                    if delta:
                        assistant_chunks.append(delta)
                        yield packet
                elif ev_name == "meta":
                    yield packet
                elif ev_name == "done":
                    d = packet["data"]  # type: ignore[assignment]
                    latency_ms = int(d.get("total_latency_ms", 0))  # type: ignore[union-attr]
                    prompt_tokens = int(d.get("prompt_tokens", 0))  # type: ignore[union-attr]
                    completion_tokens = int(d.get("completion_tokens", 0))  # type: ignore[union-attr]
                    finish_reason = str(d.get("finish_reason", "stop"))  # type: ignore[union-attr]
                    model_version = str(d.get("upstream_model", model_version))  # type: ignore[union-attr]
                    yield packet
        except LumoInferenceUnavailableError as exc:
            # Never fabricate or persist an assistant message when LUMO Pro is unavailable/untrained
            logger.warning(
                "chat_turn_model_unavailable user_id=%s request_id=%s status_code=%s",
                self.user_id,
                req_id,
                exc.status_code,
            )
            yield {
                "event": "error",
                "data": {
                    "status_code": exc.status_code,
                    "error": exc.message,
                    "model_id": OFFICIAL_MODEL_ID,
                    "request_id": req_id,
                },
            }
            return

        raw_assistant_reply = "".join(assistant_chunks)
        output_scan = ai_guardrails.validate_output(raw_assistant_reply)
        final_reply = output_scan.sanitized_text or raw_assistant_reply
        billed_tokens = max(1, completion_tokens or estimate_token_count(final_reply))

        usage_tracker.record(
            user_id=str(self.user_id),
            model_slug=OFFICIAL_MODEL_ID,
            upstream_model=model_version,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=0,
            total_latency_ms=float(latency_ms),
            continuation_count=0,
            finish_reason=finish_reason,
            request_id=req_id,
        )

        assistant_msg = await self.msg_repo.create(
            conversation_id=conv.id,
            parent_message_id=user_msg.id,
            role="assistant",
            content=final_reply,
            token_count=billed_tokens,
            latency_ms=latency_ms,
        )

        if not prior_branch and conv.title == "New Chat":
            conv.title = self._synthesize_quick_title(sanitized_prompt)

        conv.updated_at = datetime.now(timezone.utc)
        await self.session.commit()

        yield {
            "event": "assistant_message",
            "data": {
                "message_id": str(assistant_msg.id),
                "parent_id": str(user_msg.id),
                "request_id": req_id,
                "conversation_title": conv.title,
                "model_slug": OFFICIAL_MODEL_ID,
                "upstream_model": model_version,
                "token_count": billed_tokens,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": 0,
                "continuation_count": 0,
                "finish_reason": finish_reason,
                "latency_ms": latency_ms,
                "metadata": {
                    "input_security": {
                        "allowed": input_scan.allowed,
                        "pii_redacted": input_scan.pii_detected,
                    },
                    "output_security": {
                        "allowed": output_scan.allowed,
                        "pii_redacted": output_scan.pii_detected,
                    },
                },
            },
        }

    async def branch_from_edited_message(
        self,
        conversation_id: UUID,
        original_message_id: UUID,
        new_content: str,
        temperature: Optional[float] = None,
        model_slug: Optional[str] = None,
        thinking_level: str = "standard",
        max_tokens: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, object], None]:
        orig_msg = await self.msg_repo.get_by_id(original_message_id)
        if orig_msg is None or orig_msg.conversation_id != conversation_id:
            raise ValueError("Target message not found in conversation.")
        if orig_msg.role != "user":
            raise ValueError("Only user messages can be edited to fork a new branch.")

        branch_req = MessageSendRequest(
            content=new_content,
            parent_message_id=orig_msg.parent_message_id,
            model_slug=model_slug or OFFICIAL_MODEL_ID,
            thinking_level=thinking_level,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
        )
        async for event in self.stream_turn(conversation_id, branch_req, request_id=request_id):
            yield event

    async def create_share_link(
        self, conversation_id: UUID, expires_in_hours: Optional[int] = 168
    ) -> SharedConversation:
        conv = await self.conv_repo.get_user_conversation(conversation_id, self.user_id)
        if conv is None:
            raise PermissionError("Conversation not found or access denied.")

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
