from __future__ import annotations

import json
from typing import AsyncGenerator, Literal, Optional

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.vision_debugger import vision_debugger

router = APIRouter(prefix="/vision-debug", tags=["Vision & Screenshot Debugger"])

VisionModeLiteral = Literal["error_fix", "ui_to_code", "ui_audit", "diagram_to_arch"]


class VisionDebugRequest(BaseModel):
    image_data_url: str = Field(..., min_length=40, max_length=12_000_000)
    prompt: str = Field(default="", max_length=4000)
    mode: VisionModeLiteral = Field(default="error_fix")
    code_context: Optional[str] = Field(default=None, max_length=12000)
    model_slug: str = Field(default="lumo-pro-ultra")


@router.get("/status")
async def vision_debug_status():
    return vision_debugger.get_readiness()


@router.post("/analyze/stream")
async def stream_vision_debug(payload: VisionDebugRequest, request: Request):
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in vision_debugger.analyze_stream(
            image_data_url=payload.image_data_url,
            prompt=payload.prompt,
            mode=payload.mode,
            code_context=payload.code_context,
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
