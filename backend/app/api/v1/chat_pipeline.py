from __future__ import annotations

import json
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.chat_pipeline import unified_chat_pipeline
from app.ai.client import ai_client, redact_secrets
from app.ai.hybrid_router import RoutingPolicy
from app.ai.prompt_firewall import FirewallPolicy
from app.ai.telemetry import usage_tracker
from app.api.dependencies.rate_limit import rate_limit

router = APIRouter(prefix="/chat-pipeline", tags=["Unified /chat Pipeline"])


class UnifiedChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=24000)
    history: List[Dict[str, str]] = Field(default_factory=list, max_length=24)
    user_id: str = Field(default="default", max_length=120)
    model_slug: str = Field(default="auto", max_length=64)
    thinking_level: Optional[str] = Field(default=None, max_length=32)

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
    dependencies=[Depends(rate_limit(max_requests=45, window_seconds=60, scope="chat_pipeline"))],
)
async def stream_unified_chat(payload: UnifiedChatRequest, request: Request):
    """
    Main /chat streaming endpoint executing:
      Stage 1: Zero-Trust Prompt Firewall & PII Vault
      Stage 2: Cross-Chat Long-Term Memory Recall & Auto-Extraction
      Stage 3: Smart Hybrid Auto-Routing, Semantic Cache & Circuit-Breaker Failover
      Stage 4: Shared NVIDIA Nemotron 3 Ultra Streaming + Thinking + Argon Continuation
    """
    request_id = (request.headers.get("X-Correlation-ID") or "").strip() or f"pipe-{uuid.uuid4().hex[:12]}"

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            async for evt in unified_chat_pipeline.stream_chat_turn(
                prompt=payload.prompt,
                history=payload.history,
                user_id=payload.user_id,
                model_slug=payload.model_slug,
                thinking_level=payload.thinking_level,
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
                if await request.is_disconnected():
                    ai_client.cancel_request(request_id)
                    break
                event_name = evt.get("event", "message")
                data = evt.get("data", {})
                if event_name == "pipeline_complete" and isinstance(data, dict):
                    final_txt = str(data.get("final_text") or "")
                    r_chars = int(data.get("reasoning_chars") or 0)
                    usage_tracker.record(
                        user_id=payload.user_id,
                        model_slug=str(data.get("selected_model") or payload.model_slug),
                        upstream_model=str(data.get("upstream_model") or ""),
                        prompt_tokens=max(1, len(payload.prompt) // 4),
                        completion_tokens=max(1, len(final_txt) // 4) if final_txt else 0,
                        reasoning_tokens=r_chars // 4,
                        total_latency_ms=float(data.get("total_latency_ms") or 0.0),
                        continuation_count=int(data.get("continuation_count") or 0),
                        finish_reason=str(data.get("finish_reason") or "stop"),
                        request_id=request_id,
                    )
                data_json = json.dumps(data, ensure_ascii=False)
                yield f"event: {event_name}\ndata: {data_json}\n\n"
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), [ai_client._get_nvidia_api_key()])
            yield f"event: error\ndata: {json.dumps({'error': safe_msg, 'request_id': request_id})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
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
    """Generates a visual image via NVIDIA NIM GenAI (FLUX.1-schnell) with clean SVG fallback."""
    import base64
    import html
    import os
    import httpx

    clean_prompt = payload.prompt.strip()
    nvidia_key = ai_client._get_nvidia_api_key()

    if nvidia_key:
        genai_url = os.getenv(
            "NVIDIA_IMAGE_API_URL",
            "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-schnell",
        ).strip()
        try:
            async with httpx.AsyncClient(timeout=60.0) as hc:
                r = await hc.post(
                    genai_url,
                    headers={
                        "Authorization": f"Bearer {nvidia_key}",
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                    },
                    json={
                        "prompt": clean_prompt,
                        "width": 1024,
                        "height": 1024,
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
        except Exception:
            pass

    # Clean high-res visual SVG fallback so users always get a rendered image card
    safe_title = html.escape(clean_prompt[:90])
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="640" viewBox="0 0 1024 640">'
        '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#0f172a"/><stop offset="50%" stop-color="#1e3a8a"/>'
        '<stop offset="100%" stop-color="#7c3aed"/></linearGradient></defs>'
        '<rect width="1024" height="640" rx="28" fill="url(#g)"/>'
        '<circle cx="820" cy="140" r="180" fill="#38bdf8" opacity="0.18"/>'
        '<circle cx="200" cy="520" r="220" fill="#a855f7" opacity="0.20"/>'
        '<text x="64" y="120" fill="#38bdf8" font-family="sans-serif" font-size="26" font-weight="700">LUMO VISUAL STUDIO</text>'
        f'<text x="64" y="320" fill="#ffffff" font-family="sans-serif" font-size="38" font-weight="700">{safe_title}</text>'
        '<text x="64" y="560" fill="#cbd5e1" font-family="sans-serif" font-size="20">Rendered by LUMO AI Image Engine</text>'
        '</svg>'
    )
    svg_b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    data_url = f"data:image/svg+xml;base64,{svg_b64}"
    return {
        "status": "READY",
        "provider": "lumo-svg-studio",
        "data_url": data_url,
        "markdown": f"![Generated Visual]({data_url})\n\n**Visual Generated for:** {clean_prompt}",
    }
