from __future__ import annotations

import asyncio
import json
from typing import AsyncGenerator, List

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.ai.client import InferenceConfigurationError, ai_client
from app.ai.orchestrator import ai_orchestrator
from app.ai.registry import AIModelConfig, model_registry
from app.ai.telemetry import hardware_telemetry
from app.api.dependencies.auth import get_current_user, require_roles
from app.api.dependencies.quota import enforce_monthly_token_quota
from app.models.core import User
from app.schemas.ai import AIModelOut, InferenceGenerateRequest, InferenceGenerateResponse

router = APIRouter(prefix="/api/v1/ai", tags=["LUMO AI Engine"])


def _to_out(m: AIModelConfig, healthy: bool, h_code: str) -> AIModelOut:
    avail = "READY" if healthy else ("MODEL NOT CONFIGURED" if "NOT" in h_code else "BLOCKED")
    return AIModelOut(
        slug=m.slug,
        display_name=m.display_name,
        provider_type=m.provider_type,
        context_window=m.context_window,
        max_output_tokens=m.max_output_tokens,
        target_lines=m.target_lines,
        allowed_thinking_modes=m.allowed_thinking_modes,
        default_thinking_mode=m.default_thinking_mode,
        checkpoint_mapping=m.checkpoint_mapping,
        model_version=m.model_version,
        supported_tasks=m.supported_tasks,
        hardware_requirements=m.hardware_requirements,
        usage_limits=m.usage_limits,
        unlimited_product_mode=m.unlimited_product_mode,
        supports_chunk_continuation=m.supports_chunk_continuation,
        is_official_profile=m.is_official_profile,
        shared_checkpoint_disclosure=m.shared_checkpoint_disclosure,
        availability=avail,
        health_status=h_code,
        supports_vision=m.supports_vision,
        supports_tools=m.supports_tools,
        is_default=m.is_default,
    )


@router.get("/models", response_model=List[AIModelOut], status_code=status.HTTP_200_OK)
async def list_registered_models(official_only: bool = False) -> List[AIModelOut]:
    """Public model catalog returning non-sensitive availability status."""
    h = await asyncio.to_thread(ai_client.check_health)
    models = model_registry.list_official_profiles() if official_only else model_registry.list_models()
    return [
        _to_out(m, bool(h.get("healthy")), str(h.get("status", "MODEL NOT CONFIGURED")))
        for m in models
    ]


@router.get("/telemetry", status_code=status.HTTP_200_OK)
async def get_engine_telemetry(
    _admin: User = Depends(require_roles("admin", "owner")),
) -> dict:
    """Admin-only inference and GPU telemetry (P0-6)."""
    health = await asyncio.to_thread(ai_client.check_health)
    gpu = await asyncio.to_thread(hardware_telemetry.get_gpu_telemetry)
    return {
        "engine": "LUMO Self-Hosted Inference Runtime",
        "default_model": model_registry.get_default_model().slug,
        "official_models": [m.slug for m in model_registry.list_official_profiles()],
        "inference_health": health,
        "hardware": gpu,
    }


@router.post("/generate", response_model=InferenceGenerateResponse, status_code=status.HTTP_200_OK)
async def generate_sync(
    payload: InferenceGenerateRequest,
    _user: User = Depends(get_current_user),
    _quota=Depends(enforce_monthly_token_quota),
) -> InferenceGenerateResponse:
    try:
        content, metrics = await ai_orchestrator.generate_complete(payload)
        return InferenceGenerateResponse(content=content, metrics=metrics)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except InferenceConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=exc.message
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=f"AI engine inference failure: {exc}"
        ) from exc


@router.post("/stream", status_code=status.HTTP_200_OK)
async def generate_sse_stream(
    payload: InferenceGenerateRequest,
    _user: User = Depends(get_current_user),
    _quota=Depends(enforce_monthly_token_quota),
) -> StreamingResponse:
    try:
        model_registry.get_model(payload.model_slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    async def event_publisher() -> AsyncGenerator[str, None]:
        try:
            async for packet in ai_orchestrator.stream_with_fallback(payload):
                yield f"event: {packet['event']}\ndata: {json.dumps(packet['data'])}\n\n"
        except InferenceConfigurationError as exc:
            yield f"event: error\ndata: {json.dumps({'code': exc.code.value, 'error': exc.message})}\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(
        event_publisher(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )
