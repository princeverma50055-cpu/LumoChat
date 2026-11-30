from __future__ import annotations

import json
from typing import AsyncGenerator, Literal

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.council import council_engine

router = APIRouter(prefix="/council", tags=["Multi-Agent Council"])


class CouncilRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=16000)
    preset: Literal["code", "architecture", "strategy"] = Field(default="code")
    model_slug: str = Field(default="lumo-pro-ultra")


@router.get("/status")
async def council_status():
    """Returns honest readiness status and available presets for Multi-Agent Council."""
    return council_engine.get_readiness()


@router.post("/stream")
async def stream_council(payload: CouncilRequest, request: Request):
    """Streams live multi-agent debate outputs and final hardened Chair verdict via SSE."""
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in council_engine.run_stream(
            prompt=payload.prompt,
            preset=payload.preset,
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
