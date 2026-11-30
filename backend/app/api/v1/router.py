from __future__ import annotations

import json
from typing import AsyncGenerator, Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.hybrid_router import RoutingPolicy, hybrid_router

router = APIRouter(prefix="/router", tags=["Smart Hybrid Auto-Routing"])


class RouteDecideRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=16000)
    policy: Optional[RoutingPolicy] = Field(default=None)
    context_tokens: int = Field(default=0, ge=0, le=200000)
    has_attachments: bool = Field(default=False)
    record_telemetry: bool = Field(default=True)


class UpdateRouterPolicyRequest(BaseModel):
    default_policy: Optional[RoutingPolicy] = Field(default=None)
    cache_enabled: Optional[bool] = Field(default=None)
    cache_threshold: Optional[float] = Field(default=None, ge=0.75, le=0.99)
    cascade_escalation_threshold: Optional[float] = Field(default=None, ge=30.0, le=95.0)


class CircuitControlRequest(BaseModel):
    model_slug: str = Field(..., min_length=2, max_length=64)
    action: Literal["trip", "reset"]


@router.get("/status")
async def hybrid_router_status():
    """Returns live routing policy, circuit breaker states, and cost/latency telemetry."""
    return hybrid_router.get_status()


@router.post("/decide")
async def decide_model_route(payload: RouteDecideRequest):
    """Sub-millisecond dry-run complexity classifier & model route inspector."""
    decision = hybrid_router.decide_route(
        prompt=payload.prompt,
        policy=payload.policy,
        context_tokens=payload.context_tokens,
        has_attachments=payload.has_attachments,
        record_telemetry=payload.record_telemetry,
    )
    return {
        "decision": decision.to_dict(),
        "status": hybrid_router.get_status(),
    }


@router.post("/policy")
async def update_router_policy(payload: UpdateRouterPolicyRequest):
    return hybrid_router.update_config(
        default_policy=payload.default_policy,
        cache_enabled=payload.cache_enabled,
        cache_threshold=payload.cache_threshold,
        cascade_escalation_threshold=payload.cascade_escalation_threshold,
    )


@router.post("/circuit")
async def control_model_circuit(payload: CircuitControlRequest):
    try:
        circuit = hybrid_router.set_circuit_state(payload.model_slug, payload.action)
        return {"circuit": circuit, "status": hybrid_router.get_status()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/cache/clear")
async def clear_router_cache():
    cleared = hybrid_router.clear_cache()
    return {"cleared_entries": cleared, "status": hybrid_router.get_status()}


@router.post("/stream")
async def stream_auto_routed_chat(payload: RouteDecideRequest, request: Request):
    """Executes the prompt on the dynamically selected LUMO tier with live SSE streaming."""
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in hybrid_router.route_and_stream(
            prompt=payload.prompt,
            policy=payload.policy,
            context_tokens=payload.context_tokens,
            has_attachments=payload.has_attachments,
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
