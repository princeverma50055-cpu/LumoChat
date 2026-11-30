from __future__ import annotations

import json
from typing import AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.chat_pipeline import unified_chat_pipeline
from app.ai.hybrid_router import RoutingPolicy
from app.ai.prompt_firewall import FirewallPolicy

router = APIRouter(prefix="/chat-pipeline", tags=["Unified /chat Pipeline"])


class UnifiedChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=24000)
    history: List[Dict[str, str]] = Field(default_factory=list, max_length=24)
    user_id: str = Field(default="default", max_length=120)
    model_slug: str = Field(default="auto", max_length=64)
    thinking_level: Optional[str] = Field(default=None, max_length=32)

    # Feature #16: Hybrid Auto-Router controls
    auto_route: bool = Field(default=True)
    routing_policy: Optional[RoutingPolicy] = Field(default=None)

    # Feature #19: Zero-Trust PII Firewall controls
    firewall_enabled: bool = Field(default=True)
    firewall_policy: Optional[FirewallPolicy] = Field(default=None)
    rehydrate_pii: bool = Field(default=True)

    # Feature #6: Long-Term Memory controls
    memory_enabled: bool = Field(default=True)
    auto_extract_memory: bool = Field(default=True)
    memory_top_k: int = Field(default=6, ge=1, le=12)

    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)


@router.post("/stream")
async def stream_unified_chat(payload: UnifiedChatRequest, request: Request):
    """
    Main /chat streaming endpoint executing:
      Stage 1: Zero-Trust Prompt Firewall & PII Vault
      Stage 2: Cross-Chat Long-Term Memory Recall & Auto-Extraction
      Stage 3: Smart Hybrid Auto-Routing, Semantic Cache & Circuit-Breaker Failover
    """
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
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
                break
            event_name = evt.get("event", "message")
            data_json = json.dumps(evt.get("data", {}), ensure_ascii=False)
            yield f"event: {event_name}\ndata: {data_json}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
