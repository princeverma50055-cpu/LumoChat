from __future__ import annotations

import json
from typing import AsyncGenerator, Literal

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.browser_agent import browser_agent

router = APIRouter(prefix="/browser", tags=["Browser Automation Agent"])


class BrowserAgentRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    goal: str = Field(..., min_length=3, max_length=4000)
    mode: Literal["extract", "audit", "action_plan"] = Field(default="extract")
    model_slug: str = Field(default="lumo-pro-ultra")
    allow_actions: bool = Field(default=False)
    capture_screenshot: bool = Field(default=True)


@router.get("/status")
async def browser_agent_status():
    """Returns honest readiness status for the LUMO Browser Automation Agent."""
    return browser_agent.get_readiness()


@router.post("/stream")
async def stream_browser_agent(payload: BrowserAgentRequest, request: Request):
    """Streams live browser navigation, DOM extraction, screenshot, and AI analysis via SSE."""
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in browser_agent.run_stream(
            url=payload.url,
            goal=payload.goal,
            mode=payload.mode,
            model_slug=payload.model_slug,
            allow_actions=payload.allow_actions,
            capture_screenshot=payload.capture_screenshot,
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
