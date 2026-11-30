from __future__ import annotations

from typing import List, Literal, Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.ai.context_compression import context_compressor

router = APIRouter(prefix="/context", tags=["Smart Context Compression"])


class ContextMessageItem(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=64000)
    pinned: bool = Field(default=False)


class ContextAnalyzeRequest(BaseModel):
    messages: List[ContextMessageItem] = Field(..., min_length=1, max_length=500)
    max_context_tokens: int = Field(default=8192, ge=512, le=262144)
    trigger_threshold: float = Field(default=0.72, ge=0.2, le=0.98)


class ContextCompressRequest(BaseModel):
    messages: List[ContextMessageItem] = Field(..., min_length=1, max_length=500)
    strategy: Literal["balanced", "aggressive", "preserve_code"] = Field(default="balanced")
    keep_recent_turns: int = Field(default=4, ge=1, le=16)
    model_slug: str = Field(default="lumo-lite")
    prefer_llm: bool = Field(default=True)


@router.post("/analyze")
async def analyze_context_budget(payload: ContextAnalyzeRequest):
    raw_msgs = [m.model_dump() for m in payload.messages]
    return context_compressor.analyze(
        messages=raw_msgs,
        max_context_tokens=payload.max_context_tokens,
        trigger_threshold=payload.trigger_threshold,
    )


@router.post("/compress")
async def compress_context(payload: ContextCompressRequest):
    raw_msgs = [m.model_dump() for m in payload.messages]
    result = await context_compressor.compress(
        messages=raw_msgs,
        strategy=payload.strategy,
        keep_recent_turns=payload.keep_recent_turns,
        model_slug=payload.model_slug,
        prefer_llm=payload.prefer_llm,
    )
    return result.to_dict()
