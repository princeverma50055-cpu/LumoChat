from __future__ import annotations

import json
import uuid
from typing import AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.chat_pipeline import unified_chat_pipeline
from app.ai.client import ai_client, redact_secrets
from app.ai.hybrid_router import RoutingPolicy
from app.ai.prompt_firewall import FirewallPolicy
from app.ai.telemetry import usage_tracker
from app.api.dependencies.rate_limit import rate_limit

router = APIRouter(prefix="/chat-pipeline", tags=["Unified /chat Pipeline"])


class UnifiedChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=24000)
    history: List[Dict[str, str]] = Field(default_factory=list, max_length=24)
    user_id: str = Field(default="default", max_length=120)
    model_slug: str = Field(default="auto", max_length=64)
    thinking_level: Optional[str] = Field(default=None, max_length=32)

    auto_route: bool = Field(default=True)
    routing_policy: Optional[RoutingPolicy] = Field(default=None)

    firewall_enabled: bool = Field(default=True)
    firewall_policy: Optional[FirewallPolicy] = Field(default=None)
    rehydrate_pii: bool = Field(default=True)

    memory_enabled: bool = Field(default=True)
    auto_extract_memory: bool = Field(default=True)
    memory_top_k: int = Field(default=6, ge=1, le=12)

    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)


@router.post(
    "/cancel/{request_id}",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit(max_requests=60, window_seconds=60, scope="chat_pipeline_cancel"))],
)
async def cancel_unified_chat(request_id: str) -> dict:
    clean_id = (request_id or "").strip()
    if not clean_id or len(clean_id) > 128:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid request_id.")
    return {"request_id": clean_id, "cancelled": ai_client.cancel_request(clean_id)}


@router.post(
    "/stream",
    dependencies=[Depends(rate_limit(max_requests=45, window_seconds=60, scope="chat_pipeline"))],
)
async def stream_unified_chat(payload: UnifiedChatRequest, request: Request):
    """
    Main /chat streaming endpoint executing:
      Stage 1: Zero-Trust Prompt Firewall & PII Vault
      Stage 2: Cross-Chat Long-Term Memory Recall & Auto-Extraction
      Stage 3: Smart Hybrid Auto-Routing, Semantic Cache & Circuit-Breaker Failover
      Stage 4: Shared NVIDIA Nemotron 3 Ultra Streaming + Thinking + Argon Continuation
    """
    request_id = (request.headers.get("X-Correlation-ID") or "").strip() or f"pipe-{uuid.uuid4().hex[:12]}"

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            async for evt in unified_chat_pipeline.stream_chat_turn(
                prompt=payload.prompt,
                history=payload.history,
                user_id=payload.user_id,
                model_slug=payload.model_slug,
                thinking_level=payload.thinking_level,
                auto_route=payload.auto_route,
                routing_policy=payload.routing_policy,
                firewall_enabled=payload.firewall_enabled,
                firewall_policy=payload.firewall_policy,
                rehydrate_pii=payload.rehydrate_pii,
                memory_enabled=payload.memory_enabled,
                auto_extract_memory=payload.auto_extract_memory,
                memory_top_k=payload.memory_top_k,
                temperature=payload.temperature,
                request_id=request_id,
            ):
                if await request.is_disconnected():
                    ai_client.cancel_request(request_id)
                    break
                event_name = evt.get("event", "message")
                data = evt.get("data", {})
                if event_name == "pipeline_complete" and isinstance(data, dict):
                    final_txt = str(data.get("final_text") or "")
                    r_chars = int(data.get("reasoning_chars") or 0)
                    usage_tracker.record(
                        user_id=payload.user_id,
                        model_slug=str(data.get("selected_model") or payload.model_slug),
                        upstream_model=str(data.get("upstream_model") or ""),
                        prompt_tokens=max(1, len(payload.prompt) // 4),
                        completion_tokens=max(1, len(final_txt) // 4) if final_txt else 0,
                        reasoning_tokens=r_chars // 4,
                        total_latency_ms=float(data.get("total_latency_ms") or 0.0),
                        continuation_count=int(data.get("continuation_count") or 0),
                        finish_reason=str(data.get("finish_reason") or "stop"),
                        request_id=request_id,
                    )
                data_json = json.dumps(data, ensure_ascii=False)
                yield f"event: {event_name}\ndata: {data_json}\n\n"
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), [ai_client._get_nvidia_api_key()])
            yield f"event: error\ndata: {json.dumps({'error': safe_msg, 'request_id': request_id})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Lumo-Request-Id": request_id,
        },
    )
