from __future__ import annotations

import json
from typing import AsyncGenerator, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.eval_arena import EvalRubric, VoteOutcome, eval_arena_engine

router = APIRouter(prefix="/eval-arena", tags=["Model Benchmark & Prompt Eval Arena"])


class RubricPayload(BaseModel):
    must_contain: List[str] = Field(default_factory=list, max_length=20)
    must_not_contain: List[str] = Field(default_factory=list, max_length=20)
    regex_pattern: Optional[str] = Field(default=None, max_length=500)
    require_json: bool = Field(default=False)
    require_code_block: bool = Field(default=False)
    min_words: int = Field(default=0, ge=0, le=10000)
    max_words: int = Field(default=0, ge=0, le=50000)

    def to_domain(self) -> EvalRubric:
        return EvalRubric(
            must_contain=self.must_contain,
            must_not_contain=self.must_not_contain,
            regex_pattern=self.regex_pattern,
            require_json=self.require_json,
            require_code_block=self.require_code_block,
            min_words=self.min_words,
            max_words=self.max_words,
        )


class ArenaBattleRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=12000)
    models: List[str] = Field(default_factory=lambda: ["lumo-lite", "lumo-pro-ultra"], min_length=2, max_length=4)
    blind_mode: bool = Field(default=False)
    temperature: float = Field(default=0.45, ge=0.0, le=1.2)
    rubric: Optional[RubricPayload] = None


class ArenaVoteRequest(BaseModel):
    model_a: str = Field(..., min_length=2, max_length=64)
    model_b: str = Field(..., min_length=2, max_length=64)
    outcome: VoteOutcome
    prompt_preview: str = Field(default="", max_length=200)
    blind_mode: bool = Field(default=False)


class OfflineScoreRequest(BaseModel):
    candidates: List[Dict[str, str]] = Field(..., min_length=1, max_length=6)
    rubric: RubricPayload = Field(default_factory=RubricPayload)


class CreateBenchmarkCaseRequest(BaseModel):
    suite: str = Field(default="custom", min_length=2, max_length=48)
    title: str = Field(..., min_length=2, max_length=100)
    prompt: str = Field(..., min_length=4, max_length=6000)
    rubric: RubricPayload = Field(default_factory=RubricPayload)


@router.get("/status")
async def eval_arena_status():
    """Returns live ELO leaderboard, built-in benchmark suites, and recent battle log."""
    return eval_arena_engine.get_status()


@router.post("/vote")
async def record_arena_vote(payload: ArenaVoteRequest):
    try:
        return eval_arena_engine.record_vote(
            model_a=payload.model_a,
            model_b=payload.model_b,
            outcome=payload.outcome,
            prompt_preview=payload.prompt_preview,
            blind_mode=payload.blind_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/score")
async def score_candidates(payload: OfflineScoreRequest):
    """Grades candidate outputs against multi-metric assertions (works 100% offline)."""
    return eval_arena_engine.score_candidates_offline(
        candidates=payload.candidates,
        rubric=payload.rubric.to_domain(),
    )


@router.post("/suites")
async def create_benchmark_case(payload: CreateBenchmarkCaseRequest):
    case = eval_arena_engine.add_benchmark_case(
        suite=payload.suite,
        title=payload.title,
        prompt=payload.prompt,
        rubric=payload.rubric.to_domain(),
    )
    return {"status": "CREATED", "case": case.to_dict()}


@router.post("/reset-elo")
async def reset_arena_elo():
    return {"status": "RESET", "leaderboard": eval_arena_engine.reset_elo()}


@router.post("/battle/stream")
async def stream_arena_battle(payload: ArenaBattleRequest, request: Request):
    """Streams live parallel side-by-side multi-model battle tokens, TTFT, TPS, and rubric scores."""
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in eval_arena_engine.stream_arena_battle(
            prompt=payload.prompt,
            models=payload.models,
            blind_mode=payload.blind_mode,
            rubric=payload.rubric.to_domain() if payload.rubric else None,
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
