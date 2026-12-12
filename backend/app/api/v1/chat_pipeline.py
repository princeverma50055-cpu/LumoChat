from __future__ import annotations

import asyncio
import json
import os
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from app.ai.milestone1_interceptor import Milestone1StreamInterceptor
from pydantic import BaseModel, Field

from app.ai.chat_pipeline import unified_chat_pipeline
from app.ai.client import ai_client, redact_secrets
from app.ai.hybrid_router import RoutingPolicy
from app.ai.prompt_firewall import FirewallPolicy
from app.ai.telemetry import usage_tracker
from app.api.dependencies.rate_limit import rate_limit

router = APIRouter(prefix="/chat-pipeline", tags=["Unified /chat Pipeline"])

SSE_HEARTBEAT_INTERVAL_SEC = 10.0
_STREAM_END = object()


class UnifiedChatRequest(BaseModel):
    prompt: str = Field(default="", max_length=32000)
    history: List[Dict[str, str]] = Field(default_factory=list, max_length=30)
    user_id: str = Field(default="default", max_length=120)
    model_slug: str = Field(default="auto", max_length=64)
    thinking_level: Optional[str] = Field(default=None, max_length=32)
    response_length: Optional[str] = Field(default="balanced", max_length=24)
    max_tokens: Optional[int] = Field(default=None, ge=64, le=131072)
    project_instructions: Optional[str] = Field(default=None, max_length=4000)

    auto_route: bool = Field(default=True)
    routing_policy: Optional[RoutingPolicy] = Field(default=None)

    firewall_enabled: bool = Field(default=True)
    firewall_policy: Optional[FirewallPolicy] = Field(default=None)
    rehydrate_pii: bool = Field(default=True)

    memory_enabled: bool = Field(default=True)
    auto_extract_memory: bool = Field(default=True)
    memory_top_k: int = Field(default=6, ge=1, le=12)

    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    attachments: List[Dict[str, Any]] = Field(default_factory=list, max_length=5)
    web_search: bool = Field(default=False)


@router.post(
    "/cancel/{request_id}",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit(max_requests=60, window_seconds=60, scope="chat_pipeline_cancel"))],
)
async def cancel_unified_chat(request_id: str) -> dict:
    clean_id = (request_id or "").strip()
    if not clean_id or len(clean_id) > 128:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid request_id.")
    return {"request_id": clean_id, "cancelled": ai_client.cancel_request(clean_id)}


@router.post(
    "/stream",
    dependencies=[Depends(rate_limit(max_requests=60, window_seconds=60, scope="chat_pipeline"))],
)
async def stream_unified_chat(payload: UnifiedChatRequest, request: Request):
    """
    Main /chat streaming endpoint executing:
      Stage 1: Zero-Trust Prompt Firewall & PII Vault
      Stage 2: Cross-Chat Long-Term Memory Recall & Auto-Extraction
      Stage 3: Smart Hybrid Auto-Routing, Semantic Cache & Circuit-Breaker Failover
      Stage 4: Shared NVIDIA Nemotron 3 Ultra Streaming + Vision + Live Search + Continuation
    Emits SSE `: ping` heartbeats every 10s so proxies never time out idle thinking gaps.
    """
    m1_interceptor = Milestone1StreamInterceptor.from_payload(payload)
    effective_prompt = (payload.prompt or "").strip()
    if not effective_prompt and not payload.attachments:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Either prompt or attachments must be provided.",
        )
    if not effective_prompt:
        effective_prompt = "Analyze the attached image(s) or file(s) in detail."

    request_id = (request.headers.get("X-Correlation-ID") or "").strip() or f"pipe-{uuid.uuid4().hex[:12]}"

    async def event_generator() -> AsyncGenerator[str, None]:
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=256)

        async def _producer() -> None:
            try:
                async for evt in unified_chat_pipeline.stream_chat_turn(
                    prompt=effective_prompt,
                    history=payload.history,
                    user_id=payload.user_id,
                    model_slug=payload.model_slug,
                    thinking_level=payload.thinking_level,
                    response_length=payload.response_length or "balanced",
                    max_tokens=payload.max_tokens,
                    project_instructions=payload.project_instructions,
                    auto_route=payload.auto_route,
                    routing_policy=payload.routing_policy,
                    firewall_enabled=payload.firewall_enabled,
                    firewall_policy=payload.firewall_policy,
                    rehydrate_pii=payload.rehydrate_pii,
                    memory_enabled=payload.memory_enabled,
                    auto_extract_memory=payload.auto_extract_memory,
                    memory_top_k=payload.memory_top_k,
                    temperature=payload.temperature,
                    attachments=payload.attachments,
                    web_search=payload.web_search,
                    request_id=request_id,
                ):
                    await queue.put(evt)
            except asyncio.CancelledError:
                ai_client.cancel_request(request_id)
                raise
            except Exception as exc:
                safe_msg = redact_secrets(str(exc), [ai_client._get_nvidia_api_key()])
                await queue.put(
                    {
                        "event": "error",
                        "data": {"error": safe_msg, "request_id": request_id},
                    }
                )
            finally:
                await queue.put(_STREAM_END)

        producer_task = asyncio.create_task(_producer())
        try:
            while True:
                if await request.is_disconnected():
                    ai_client.cancel_request(request_id)
                    break

                try:
                    item = await asyncio.wait_for(
                        queue.get(), timeout=SSE_HEARTBEAT_INTERVAL_SEC
                    )
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        ai_client.cancel_request(request_id)
                        break
                    yield ": ping\n\n"
                    continue

                if item is _STREAM_END:
                    break

                event_name = item.get("event", "message")
                data = item.get("data", {})
                if event_name == "pipeline_complete" and isinstance(data, dict):
                    final_txt = str(data.get("final_text") or "")
                    r_chars = int(data.get("reasoning_chars") or 0)
                    usage_tracker.record(
                        user_id=payload.user_id,
                        model_slug=str(data.get("selected_model") or payload.model_slug),
                        upstream_model=str(data.get("upstream_model") or ""),
                        prompt_tokens=max(1, len(effective_prompt) // 4),
                        completion_tokens=max(1, len(final_txt) // 4) if final_txt else 0,
                        reasoning_tokens=r_chars // 4,
                        total_latency_ms=float(data.get("total_latency_ms") or 0.0),
                        continuation_count=int(data.get("continuation_count") or 0),
                        finish_reason=str(data.get("finish_reason") or "stop"),
                        request_id=request_id,
                    )
                data_json = json.dumps(data, ensure_ascii=False)
                yield f"event: {event_name}\ndata: {data_json}\n\n"
        finally:
            if not producer_task.done():
                ai_client.cancel_request(request_id)
                producer_task.cancel()
                try:
                    await producer_task
                except (asyncio.CancelledError, Exception):
                    pass

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        m1_interceptor.wrap_sse_stream(event_generator()),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Lumo-Request-Id": request_id,
        },
    )


class ImageGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=2000)
    aspect_ratio: str = Field(default="1:1", max_length=16)


@router.post(
    "/image",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit(max_requests=20, window_seconds=60, scope="chat_pipeline_image"))],
)
async def generate_chat_image(payload: ImageGenerateRequest) -> dict:
    """
    Generates a real visual image via NVIDIA NIM GenAI (FLUX.1-schnell).
    Never fakes success with an SVG placeholder; raises honest 503 if unavailable.
    """
    clean_prompt = payload.prompt.strip()
    nvidia_key = ai_client._get_nvidia_api_key()
    if not nvidia_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="IMAGE_MODEL_NOT_CONFIGURED — NVIDIA_API_KEY is not set.",
        )

    genai_url = os.getenv(
        "NVIDIA_IMAGE_API_URL",
        "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-schnell",
    ).strip()

    dim_map = {
        "16:9": (1344, 768),
        "9:16": (768, 1344),
        "4:3": (1152, 896),
        "1:1": (1024, 1024),
    }
    width, height = dim_map.get(payload.aspect_ratio.strip(), (1024, 1024))

    last_err = "Image provider did not return image bytes."
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=15.0, read=75.0, write=30.0, pool=15.0)) as hc:
        for attempt in range(2):
            try:
                r = await hc.post(
                    genai_url,
                    headers={
                        "Authorization": f"Bearer {nvidia_key}",
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                    },
                    json={
                        "prompt": clean_prompt,
                        "width": width,
                        "height": height,
                        "seed": 0,
                        "steps": 4,
                    },
                )
                if r.status_code == 200:
                    data = r.json()
                    b64 = (
                        data.get("image")
                        or ((data.get("artifacts") or [{}])[0].get("base64"))
                        or ""
                    )
                    if b64:
                        mime = "image/jpeg" if b64.startswith("/9j/") else "image/png"
                        data_url = f"data:{mime};base64,{b64}"
                        return {
                            "status": "READY",
                            "provider": "nvidia-nim-flux",
                            "data_url": data_url,
                            "markdown": f"![Generated Image]({data_url})\n\n**Prompt:** {clean_prompt}",
                        }
                    last_err = "Empty image payload returned by provider."
                elif r.status_code in (429, 502, 503, 504) and attempt == 0:
                    await asyncio.sleep(1.5)
                    continue
                else:
                    last_err = redact_secrets(
                        f"HTTP {r.status_code}: {r.text[:200]}", [nvidia_key]
                    )
                    break
            except Exception as exc:
                last_err = redact_secrets(str(exc), [nvidia_key])
                if attempt == 0:
                    await asyncio.sleep(1.0)
                    continue

    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=f"IMAGE_GENERATION_UNAVAILABLE — {last_err}",
    )
