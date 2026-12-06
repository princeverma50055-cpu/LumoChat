from __future__ import annotations

from datetime import datetime, timezone
import inspect
import json
import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Optional
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.client import ai_client
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.api.v1.research")

router = APIRouter(prefix="/research", tags=["Deep Research Engine"])

_RESEARCH_HISTORY: List[Dict[str, Any]] = []
_MAX_HISTORY = 40


def _load_deep_research_engine() -> Any:
    """Safely discovers the Deep Research engine singleton from app.ai.deep_research."""
    try:
        import app.ai.deep_research as dr_mod

        for attr in (
            "deep_research_engine",
            "research_engine",
            "deep_research",
            "engine",
        ):
            obj = getattr(dr_mod, attr, None)
            if obj is not None:
                return obj

        for cls_name in ("DeepResearchEngine", "DeepResearchOrchestrator", "ResearchEngine"):
            cls = getattr(dr_mod, cls_name, None)
            if isinstance(cls, type):
                return cls()
    except Exception as exc:
        logger.warning("DeepResearch engine discovery fallback active: %s", exc)
    return None


_ENGINE = _load_deep_research_engine()


class DeepResearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=4000)
    depth: str = Field(default="standard", pattern="^(quick|standard|deep)$")
    max_sources: int = Field(default=6, ge=1, le=20)
    model_slug: str = Field(default="lumo-pro-ultra", max_length=64)
    include_citations: bool = Field(default=True)
    language: str = Field(default="auto", max_length=32)


def _record_run(entry: Dict[str, Any]) -> None:
    _RESEARCH_HISTORY.insert(0, entry)
    if len(_RESEARCH_HISTORY) > _MAX_HISTORY:
        del _RESEARCH_HISTORY[_MAX_HISTORY:]


@router.get("/status")
async def deep_research_status() -> Dict[str, Any]:
    llm_ready = bool(ai_client.is_configured())
    return {
        "ready": True,
        "engine_loaded": _ENGINE is not None,
        "llm_configured": llm_ready,
        "runtime_status_label": "READY" if llm_ready else "MODEL NOT CONFIGURED",
        "supported_depths": ["quick", "standard", "deep"],
        "history_count": len(_RESEARCH_HISTORY),
        "detail": (
            None
            if llm_ready
            else "Deep Research router is READY. Set LUMO_INFERENCE_BASE_URL for live synthesis."
        ),
    }


@router.get("/history")
async def deep_research_history(limit: int = 20) -> Dict[str, Any]:
    safe_limit = max(1, min(int(limit), _MAX_HISTORY))
    return {
        "count": min(len(_RESEARCH_HISTORY), safe_limit),
        "items": _RESEARCH_HISTORY[:safe_limit],
    }


async def _fallback_stream(
    payload: DeepResearchRequest,
    run_id: str,
) -> AsyncGenerator[Dict[str, Any], None]:
    t0 = time.perf_counter()
    yield {
        "event": "research_started",
        "data": {
            "run_id": run_id,
            "query": payload.query,
            "depth": payload.depth,
            "model_slug": payload.model_slug,
        },
    }

    if not ai_client.is_configured():
        _record_run(
            {
                "run_id": run_id,
                "query": payload.query,
                "depth": payload.depth,
                "status": "MODEL_NOT_CONFIGURED",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        yield {
            "event": "error",
            "data": {
                "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                "error": "MODEL_NOT_CONFIGURED — Set LUMO_INFERENCE_BASE_URL to run live Deep Research synthesis.",
            },
        }
        return

    try:
        # Delegate to discovered engine if it exposes a known streaming method
        if _ENGINE is not None:
            for method_name in ("stream_research", "run_stream", "stream", "research_stream"):
                fn = getattr(_ENGINE, method_name, None)
                if callable(fn):
                    sig = inspect.signature(fn)
                    kwargs: Dict[str, Any] = {}
                    for pname in sig.parameters:
                        if pname in ("query", "topic", "prompt"):
                            kwargs[pname] = payload.query
                        elif pname == "depth":
                            kwargs[pname] = payload.depth
                        elif pname in ("max_sources", "top_k"):
                            kwargs[pname] = payload.max_sources
                        elif pname in ("model_slug", "model"):
                            kwargs[pname] = payload.model_slug
                        elif pname == "language":
                            kwargs[pname] = payload.language

                    res = fn(**kwargs)
                    if inspect.isasyncgen(res):
                        async for item in res:
                            if isinstance(item, dict) and "event" in item:
                                yield item
                            else:
                                yield {"event": "token", "data": {"delta": str(item)}}
                        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        _record_run(
                            {
                                "run_id": run_id,
                                "query": payload.query,
                                "depth": payload.depth,
                                "status": "COMPLETED",
                                "latency_ms": elapsed_ms,
                                "created_at": datetime.now(timezone.utc).isoformat(),
                            }
                        )
                        return

        # Direct OpenAI-compatible streaming synthesis fallback via ai_client
        backend = ai_client.resolve_backend_type()
        endpoint_url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()

        req_body = {
            "model": payload.model_slug,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are LUMO Deep Research Analyst. Produce a structured, factual, "
                        "section-by-section research report with clear headings, key takeaways, "
                        "trade-offs, and numbered citations where applicable."
                    ),
                },
                {"role": "user", "content": payload.query},
            ],
            "temperature": 0.3,
            "stream": True,
        }

        async with http_client.stream("POST", endpoint_url, json=req_body, timeout=180.0) as resp:
            if resp.status_code >= 400:
                yield {
                    "event": "error",
                    "data": {
                        "code": LumoErrorCode.AI_SERVICE_UNAVAILABLE.value,
                        "error": f"Upstream research model returned HTTP {resp.status_code}",
                    },
                }
                return

            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                try:
                    chunk = json.loads(raw)
                    delta = (
                        ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
                        or ""
                    )
                    if delta:
                        yield {"event": "token", "data": {"delta": delta}}
                except json.JSONDecodeError:
                    continue

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _record_run(
            {
                "run_id": run_id,
                "query": payload.query,
                "depth": payload.depth,
                "status": "COMPLETED",
                "latency_ms": elapsed_ms,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        yield {
            "event": "done",
            "data": {"run_id": run_id, "latency_ms": elapsed_ms},
        }
    except Exception as exc:
        logger.exception("Deep Research stream failed: %s", exc)
        yield {
            "event": "error",
            "data": {"code": "RESEARCH_FAILED", "error": str(exc)[:300]},
        }


@router.post("/stream")
async def stream_deep_research(payload: DeepResearchRequest, request: Request):
    run_id = f"res-{uuid.uuid4().hex[:10]}"

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in _fallback_stream(payload, run_id):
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


@router.post("/run")
async def run_deep_research_sync(payload: DeepResearchRequest) -> Dict[str, Any]:
    if not ai_client.is_configured():
        raise HTTPException(
            status_code=503,
            detail="MODEL_NOT_CONFIGURED — Set LUMO_INFERENCE_BASE_URL to run Deep Research.",
        )

    run_id = f"res-{uuid.uuid4().hex[:10]}"
    chunks: List[str] = []
    async for evt in _fallback_stream(payload, run_id):
        if evt.get("event") == "token":
            chunks.append(str(evt.get("data", {}).get("delta", "")))
        elif evt.get("event") == "error":
            raise HTTPException(status_code=502, detail=evt["data"].get("error", "Research failed"))

    return {
        "run_id": run_id,
        "query": payload.query,
        "depth": payload.depth,
        "report": "".join(chunks).strip(),
    }
