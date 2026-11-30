from __future__ import annotations

import json
from typing import AsyncGenerator, Literal, Optional

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.repo_analyzer import repo_analyzer_engine

router = APIRouter(prefix="/repo", tags=["GitHub Repo Analyzer"])


class AnalyzeRepoRequest(BaseModel):
    repo_url: str = Field(..., min_length=3, max_length=500)
    focus: Literal["full", "security", "architecture", "pr_fixes"] = Field(default="full")
    question: Optional[str] = Field(default=None, max_length=2000)
    github_token: Optional[str] = Field(default=None, max_length=256)
    model_slug: str = Field(default="lumo-pro-ultra")


class SearchRepoRequest(BaseModel):
    repo_key: str = Field(..., min_length=3, max_length=200)
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=6, ge=1, le=15)


@router.get("/status")
async def repo_analyzer_status():
    return repo_analyzer_engine.get_readiness()


@router.post("/search")
async def search_indexed_repo(payload: SearchRepoRequest):
    hits = repo_analyzer_engine.search_repo_code(
        repo_key=payload.repo_key,
        query=payload.query,
        top_k=payload.top_k,
    )
    return {"repo_key": payload.repo_key.lower(), "count": len(hits), "matches": hits}


@router.post("/analyze/stream")
async def analyze_repo_stream(payload: AnalyzeRepoRequest, request: Request):
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in repo_analyzer_engine.analyze_stream(
            repo_input=payload.repo_url,
            focus=payload.focus,
            custom_question=payload.question,
            github_token=payload.github_token,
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
