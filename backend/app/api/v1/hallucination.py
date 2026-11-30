from __future__ import annotations

import json
from typing import AsyncGenerator, List, Optional

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.hallucination_checker import hallucination_checker

router = APIRouter(prefix="/hallucination", tags=["Hallucination Checker & Claim Verifier"])


class VerifyClaimsRequest(BaseModel):
    response_text: str = Field(..., min_length=10, max_length=24000)
    sources: List[str] = Field(default_factory=list, max_length=20)
    auto_rewrite: bool = Field(default=False)
    model_slug: str = Field(default="lumo-pro-ultra")


@router.get("/status")
async def hallucination_checker_status():
    """Returns verifier readiness and historical hallucination audit telemetry."""
    return hallucination_checker.get_readiness()


@router.post("/verify")
async def verify_claims_json(payload: VerifyClaimsRequest):
    """Instant claim-by-claim grounding check (works 100% offline without GPU)."""
    return hallucination_checker.verify_response_sync(
        response_text=payload.response_text,
        sources=payload.sources,
    )


@router.post("/verify/stream")
async def verify_claims_stream(payload: VerifyClaimsRequest, request: Request):
    """Streams per-claim verdicts, trust score, and optional AI auto-corrected rewrite via SSE."""
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in hallucination_checker.verify_and_rewrite_stream(
            response_text=payload.response_text,
            sources=payload.sources,
            auto_rewrite=payload.auto_rewrite,
            model_slug=payload.model_slug,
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
