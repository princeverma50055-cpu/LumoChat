from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.client import ai_client, scrub_secrets
from app.ai.long_form import controlled_continuation_engine
from app.ai.registry import (
    get_registry_summary,
    resolve_tier_routing_policy,
)

logger = logging.getLogger("lumo.api.v1.chat_pipeline")

router = APIRouter(prefix="/chat-pipeline", tags=["Unified Chat Pipeline"])

# Lightweight in-process sliding-window rate limiter per client IP / user
_RATE_WINDOW_S = 60.0
_RATE_LIMIT_MAX_REQ = 45
_RATE_BUCKETS: Dict[str, List[float]] = {}


def _check_rate_limit(identity: str) -> Tuple[bool, int]:
    now = time.time()
    cutoff = now - _RATE_WINDOW_S
    timestamps = [t for t in _RATE_BUCKETS.get(identity, []) if t > cutoff]
    if len(timestamps) >= _RATE_LIMIT_MAX_REQ:
        retry_after = max(1, int(_RATE_WINDOW_S - (now - timestamps[0])))
        _RATE_BUCKETS[identity] = timestamps
        return False, retry_after
    timestamps.append(now)
    _RATE_BUCKETS[identity] = timestamps
    return True, 0


def _try_firewall_inspect(text: str, policy: Optional[str]) -> Optional[Dict[str, Any]]:
    try:
        from app.ai.prompt_firewall import prompt_firewall

        return prompt_firewall.inspect(text=text, policy=policy or "dpdp_india", record_audit=True)
    except Exception:
        return None


def _try_firewall_deanonymize(vault_session_id: str, text: str) -> str:
    try:
        from app.ai.prompt_firewall import prompt_firewall

        res = prompt_firewall.deanonymize(vault_session_id=vault_session_id, text=text)
        return str(res.get("restored_text") or text)
    except Exception:
        return text


def _try_memory_recall(user_id: str, query: str, top_k: int) -> Dict[str, Any]:
    try:
        from app.ai.long_term_memory import long_term_memory

        return long_term_memory.recall(user_id=user_id, query=query, top_k=top_k)
    except Exception:
        return {"count": 0, "items": [], "prompt_block": ""}


def _try_memory_extract(user_id: str, text: str) -> None:
    try:
        from app.ai.long_term_memory import long_term_memory

        long_term_memory.extract_from_text(user_id=user_id, text=text)
    except Exception:
        pass


class ChatHistoryItem(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str = Field(..., max_length=60000)


class ChatPipelineRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=60000)
    history: List[ChatHistoryItem] = Field(default_factory=list, max_length=40)
    system_prompt: Optional[str] = Field(default=None, max_length=12000)
    user_id: str = Field(default="default", max_length=128)
    model_slug: str = Field(default="lumo-pro", max_length=64)
    thinking_level: Optional[str] = Field(default=None, max_length=32)
    enable_thinking: Optional[bool] = Field(default=True)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=32768)
    temperature: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    auto_route: bool = Field(default=False)
    routing_policy: Optional[str] = Field(default=None, max_length=32)
    firewall_enabled: bool = Field(default=True)
    firewall_policy: Optional[str] = Field(default="dpdp_india", max_length=32)
    rehydrate_pii: bool = Field(default=True)
    memory_enabled: bool = Field(default=True)
    auto_extract_memory: bool = Field(default=True)
    memory_top_k: int = Field(default=6, ge=1, le=20)


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.get("/models")
async def list_pipeline_models() -> Dict[str, Any]:
    return {
        **get_registry_summary(),
        "provider_status": ai_client.get_provider_status(),
    }


@router.get("/usage")
async def get_pipeline_usage() -> Dict[str, Any]:
    return {
        "usage": ai_client.get_usage_summary(),
        "provider_status": ai_client.get_provider_status(),
    }


@router.post("/stream")
async def stream_unified_chat_pipeline(payload: ChatPipelineRequest, request: Request):
    client_ip = (
        (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        or (request.client.host if request.client else "unknown")
    )
    identity = f"{payload.user_id}:{client_ip}"
    allowed, retry_after = _check_rate_limit(identity)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Retry after {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )

    async def event_stream() -> AsyncGenerator[str, None]:
        effective_prompt = payload.prompt.strip()
        vault_session_id: Optional[str] = None

        # Stage 1: Zero-Trust Prompt Firewall & PII Vault
        if payload.firewall_enabled:
            inspection = _try_firewall_inspect(effective_prompt, payload.firewall_policy)
            if inspection:
                yield _sse(
                    "pipeline_firewall",
                    {
                        "decision": inspection.get("decision"),
                        "blocked": bool(inspection.get("blocked")),
                        "vault_token_count": int(inspection.get("vault_token_count") or 0),
                    },
                )
                if inspection.get("blocked"):
                    yield _sse(
                        "error",
                        {
                            "code": "FIREWALL_BLOCKED",
                            "error": "Prompt blocked by Zero-Trust Prompt Firewall.",
                        },
                    )
                    yield "data: [DONE]\n\n"
                    return
                if inspection.get("decision") == "REDACT_AND_ALLOW" and inspection.get("sanitized_text"):
                    effective_prompt = str(inspection["sanitized_text"])
                    vault_session_id = inspection.get("vault_session_id")

        # Stage 2: Cross-Chat Long-Term Memory Recall
        memory_block = ""
        if payload.memory_enabled:
            recalled = _try_memory_recall(payload.user_id, effective_prompt, payload.memory_top_k)
            memory_block = str(recalled.get("prompt_block") or "")
            yield _sse(
                "pipeline_memory",
                {"recalled_count": int(recalled.get("count") or 0)},
            )
            if payload.auto_extract_memory and len(effective_prompt) >= 16:
                _try_memory_extract(payload.user_id, effective_prompt)

        # Stage 3: Smart Tier Routing (All 4 Lumo Tiers -> NVIDIA Nemotron 3 Ultra)
        tier_policy = resolve_tier_routing_policy(
            slug=payload.model_slug,
            thinking_mode=payload.thinking_level,
            requested_max_tokens=payload.max_tokens,
            requested_temperature=payload.temperature,
            requested_top_p=payload.top_p,
            enable_thinking=payload.enable_thinking,
        )

        yield _sse(
            "pipeline_routing",
            {
                "selected_model": tier_policy.canonical_slug,
                "display_name": tier_policy.display_name,
                "tier": tier_policy.tier,
                "max_output_tokens": tier_policy.max_output_tokens,
                "target_code_lines": tier_policy.target_code_lines,
                "has_artificial_tier_cap": tier_policy.has_artificial_tier_cap,
                "controlled_continuation": tier_policy.allow_controlled_continuation,
                "enable_thinking": tier_policy.enable_thinking,
                "auto_routed": bool(payload.auto_route),
            },
        )

        # Assemble system instructions + history + user message cleanly
        system_chunks = [
            "You are LUMO AI, an advanced, honest, and helpful assistant.",
            tier_policy.system_tier_guidance,
        ]
        if payload.system_prompt:
            system_chunks.append(payload.system_prompt.strip())
        if memory_block:
            system_chunks.append(memory_block)

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": "\n\n".join(c for c in system_chunks if c)}
        ]
        for item in payload.history:
            messages.append({"role": item.role, "content": item.content})
        messages.append({"role": "user", "content": effective_prompt})

        # Stage 4: Stream via ControlledContinuationEngine (Argon Ultra) or direct shared client
        final_text = ""
        final_reasoning = ""
        usage_summary: Dict[str, Any] = {}
        finish_reason = "stop"
        segments = 1
        truncated = False
        continuation_limit_reached = False

        try:
            stream_source = (
                controlled_continuation_engine.stream_with_continuation(
                    messages=messages,
                    policy=tier_policy,
                    is_disconnected=request.is_disconnected,
                )
                if tier_policy.allow_controlled_continuation
                else ai_client.stream_chat(
                    messages=messages,
                    model_slug=tier_policy.canonical_slug,
                    tier_policy=tier_policy,
                )
            )

            async for evt in stream_source:
                if await request.is_disconnected():
                    logger.info("Client disconnected; cancelling stream for tier=%s", tier_policy.canonical_slug)
                    return

                etype = evt.get("type")
                if etype == "provider_selected":
                    yield _sse("provider_selected", evt)
                elif etype == "reasoning":
                    yield _sse("reasoning", {"delta": evt.get("delta", ""), "segment": evt.get("segment", 1)})
                elif etype == "token":
                    yield _sse("token", {"delta": evt.get("delta", ""), "segment": evt.get("segment", 1)})
                elif etype == "continuation_started":
                    yield _sse("continuation_started", evt)
                elif etype == "error":
                    yield _sse(
                        "error",
                        {
                            "code": evt.get("code", "AI_SERVICE_UNAVAILABLE"),
                            "error": scrub_secrets(str(evt.get("error") or "Provider error")),
                        },
                    )
                    yield "data: [DONE]\n\n"
                    return
                elif etype == "done":
                    final_text = str(evt.get("text") or "")
                    final_reasoning = str(evt.get("reasoning_text") or "")
                    usage_summary = evt.get("usage") or {}
                    finish_reason = str(evt.get("finish_reason") or "stop")
                    segments = int(evt.get("segments") or 1)
                    truncated = bool(evt.get("truncated", finish_reason == "length"))
                    continuation_limit_reached = bool(evt.get("continuation_limit_reached", False))

        except asyncio.CancelledError:
            logger.info("Stream task cancelled by client for tier=%s", tier_policy.canonical_slug)
            return
        except Exception as exc:
            logger.exception("Unhandled chat pipeline error: %s", scrub_secrets(str(exc)))
            yield _sse(
                "error",
                {
                    "code": "PIPELINE_ERROR",
                    "error": scrub_secrets(str(exc))[:260],
                },
            )
            yield "data: [DONE]\n\n"
            return

        # Rehydrate vaulted PII tokens locally before completing response if requested
        rehydrated_text: Optional[str] = None
        if payload.rehydrate_pii and vault_session_id and final_text:
            rehydrated_text = _try_firewall_deanonymize(vault_session_id, final_text)

        # If a constrained tier (e.g. Lite 512 tokens) spent all budget on thinking without final content
        if not final_text.strip() and final_reasoning.strip() and finish_reason == "length":
            final_text = (
                "Output token limit for this tier was reached during reasoning before a final answer "
                "could be completed. Click **Continue** or switch to **LUMO Pro** / **LUMO Pro Ultra**."
            )
            yield _sse("token", {"delta": final_text, "segment": segments})

        yield _sse("usage", usage_summary)
        yield _sse(
            "pipeline_complete",
            {
                "selected_model": tier_policy.canonical_slug,
                "finish_reason": finish_reason,
                "segments": segments,
                "truncated": truncated,
                "continuation_limit_reached": continuation_limit_reached,
                "final_text": rehydrated_text or final_text,
                "rehydrated_text": rehydrated_text,
                "reasoning_text": final_reasoning,
                "usage": usage_summary,
            },
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
