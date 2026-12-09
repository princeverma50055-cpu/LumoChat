import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import AsyncGenerator, Dict, List, Optional
from uuid import UUID
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.cognitive_pipeline import cognitive_pipeline
from app.ai.orchestrator import AIOrchestrator, ai_orchestrator
from app.ai.telemetry import usage_tracker
from app.core.service_bridge import get_memory_brain
from app.models.chat import Conversation, Message, SharedConversation
from app.repositories.chat_repo import (
    ConversationRepository,
    MessageRepository,
    ProjectRepository,
    SharedConversationRepository,
)
from app.schemas.ai import ChatMessageInput, InferenceGenerateRequest
from app.schemas.chat import MessageSendRequest
from app.security.ai_guardrails import ai_guardrails


def estimate_token_count(text: str) -> int:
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
        self,
        conversation_id: UUID,
        payload: MessageSendRequest,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, object], None]:
        req_id = request_id or f"chat-{uuid.uuid4().hex[:12]}"
        input_scan = ai_guardrails.validate_input(payload.content, str(self.user_id))
        if not input_scan.allowed:
            yield {
                "event": "error",
                "data": {
                    "error": input_scan.blocked_reason or "Blocked by LUMO Security Guardrails.",
                    "security_scan": input_scan.model_dump() if hasattr(input_scan, "model_dump") else {},
                    "request_id": req_id,
                },
            }
            return

        sanitized_prompt = input_scan.sanitized_text or payload.content

        conv = await self.conv_repo.get_user_conversation(conversation_id, self.user_id)
        if conv is None:
            existing = await self.conv_repo.get_by_id(conversation_id)
            conv = await self.conv_repo.create(
                id=conversation_id if existing is None else None,
                user_id=self.user_id,
                title=self._synthesize_quick_title(sanitized_prompt),
                model_slug=payload.model_slug or "lumo-pro",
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

        user_msg = await self.msg_repo.create(
            conversation_id=conv.id,
            parent_message_id=effective_parent_id,
            role="user",
            content=sanitized_prompt,
            token_count=estimate_token_count(sanitized_prompt),
        )
        await self.session.commit()

        history_dicts = [{"role": m.role, "content": m.content} for m in prior_branch]
        cog_plan = cognitive_pipeline.pre_inference_plan(
            user_id=str(self.user_id),
            prompt=sanitized_prompt,
            context_messages=history_dicts,
        )
        try:
            mem_brain = get_memory_brain()
            if hasattr(mem_brain, "retrieve_context"):
                mem_brain.retrieve_context(str(self.user_id), sanitized_prompt)
        except Exception:
            pass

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
            prompt=sanitized_prompt,
            chat_history=history_inputs,
            system_prompt=custom_system_prompt,
            thinking_level=payload.thinking_level,
            enable_thinking=payload.enable_thinking,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            stream=True,
        )

        yield {
            "event": "user_message",
            "data": {
                "message_id": str(user_msg.id),
                "parent_id": str(effective_parent_id) if effective_parent_id else None,
                "request_id": req_id,
            },
        }

        assistant_chunks: List[str] = []
        latency_ms = 0
        est_tokens = 1
        prompt_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0
        continuation_count = 0
        finish_reason = "stop"
        upstream_model = ""
        resolved_model = active_model

        async for packet in self.orchestrator.stream_with_fallback(
            inference_req, request_id=req_id
        ):
            ev_name = packet["event"]
            if ev_name == "token":
                assistant_chunks.append(packet["data"]["delta"])  # type: ignore[index]
                yield packet
            elif ev_name in ("reasoning", "continuation"):
                yield packet
            elif ev_name == "done":
                metrics_data = packet["data"]  # type: ignore[assignment]
                latency_ms = int(metrics_data.get("total_latency_ms", 0))  # type: ignore[union-attr]
                est_tokens = int(metrics_data.get("estimated_tokens", 1))  # type: ignore[union-attr]
                prompt_tokens = int(metrics_data.get("prompt_tokens", 0))  # type: ignore[union-attr]
                completion_tokens = int(metrics_data.get("completion_tokens", est_tokens))  # type: ignore[union-attr]
                reasoning_tokens = int(metrics_data.get("reasoning_tokens", 0))  # type: ignore[union-attr]
                continuation_count = int(metrics_data.get("continuation_count", 0))  # type: ignore[union-attr]
                finish_reason = str(metrics_data.get("finish_reason", "stop"))  # type: ignore[union-attr]
                upstream_model = str(metrics_data.get("upstream_model", ""))  # type: ignore[union-attr]
                resolved_model = str(metrics_data.get("model_slug", active_model))  # type: ignore[union-attr]

        raw_assistant_reply = "".join(assistant_chunks)
        output_scan = ai_guardrails.validate_output(raw_assistant_reply)
        verified_reply = output_scan.sanitized_text or raw_assistant_reply
        cog_verify = cognitive_pipeline.post_inference_verify(
            prompt=sanitized_prompt,
            generated_answer=verified_reply,
            plan_steps=cog_plan.get("plan_steps"),
        )
        final_reply = cognitive_pipeline.strip_hidden_chain_of_thought(verified_reply)
        billed_tokens = max(1, completion_tokens + reasoning_tokens)

        usage_tracker.record(
            user_id=str(self.user_id),
            model_slug=resolved_model,
            upstream_model=upstream_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            total_latency_ms=float(latency_ms),
            continuation_count=continuation_count,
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
                "model_slug": resolved_model,
                "upstream_model": upstream_model,
                "token_count": billed_tokens,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "continuation_count": continuation_count,
                "finish_reason": finish_reason,
                "latency_ms": latency_ms,
                "metadata": {
                    "input_security": {"allowed": input_scan.allowed, "pii_redacted": input_scan.pii_detected},
                    "output_security": {"allowed": output_scan.allowed, "pii_redacted": output_scan.pii_detected},
                    "cognitive_verification": {
                        "verified": cog_verify.verified,
                        "confidence_score": cog_verify.confidence_score,
                        "plan_steps": cog_verify.plan_steps,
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
            model_slug=model_slug,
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
