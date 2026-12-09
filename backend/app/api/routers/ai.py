from __future__ import annotations

import asyncio
import json
import uuid
from typing import AsyncGenerator, List

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.ai.client import InferenceConfigurationError, ai_client, redact_secrets
from app.ai.orchestrator import ai_orchestrator
from app.ai.registry import AIModelConfig, model_registry
from app.ai.telemetry import hardware_telemetry, usage_tracker
from app.api.dependencies.auth import get_current_user, require_roles
from app.api.dependencies.quota import enforce_monthly_token_quota
from app.api.dependencies.rate_limit import rate_limit
from app.models.core import User
from app.schemas.ai import AIModelOut, InferenceGenerateRequest, InferenceGenerateResponse

router = APIRouter(prefix="/api/v1/ai", tags=["LUMO AI Engine"])


def _to_out(m: AIModelConfig, healthy: bool, h_code: str) -> AIModelOut:
    avail = "READY" if healthy else ("MODEL NOT CONFIGURED" if "NOT" in h_code else "BLOCKED")
    return AIModelOut(
        slug=m.slug,
        display_name=m.display_name,
        provider_type=m.provider_type,
        upstream_model_id=m.resolve_upstream_model(),
        context_window=m.context_window,
        max_output_tokens=m.max_output_tokens,
        enforce_tier_output_cap=m.enforce_tier_output_cap,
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
    """Admin-only inference, usage, and GPU telemetry."""
    health = await asyncio.to_thread(ai_client.check_health)
    gpu = await asyncio.to_thread(hardware_telemetry.get_gpu_telemetry)
    return {
        "engine": "LUMO NVIDIA Nemotron 3 Ultra + Core Runtime",
        "default_model": model_registry.get_default_model().slug,
        "official_models": [m.slug for m in model_registry.list_official_profiles()],
        "inference_health": health,
        "usage_summary": usage_tracker.get_global_summary(),
        "hardware": gpu,
    }


@router.get("/usage", status_code=status.HTTP_200_OK)
async def get_my_ai_usage(
    current_user: User = Depends(get_current_user),
) -> dict:
    """Returns authenticated user's token, tier, and continuation usage summary."""
    return usage_tracker.get_user_summary(str(current_user.id))


@router.post(
    "/cancel/{request_id}",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit(max_requests=60, window_seconds=60, scope="ai_cancel"))],
)
async def cancel_generation(
    request_id: str,
    _user: User = Depends(get_current_user),
) -> dict:
    """Stops an in-flight AI generation stream safely."""
    clean_id = (request_id or "").strip()
    if not clean_id or len(clean_id) > 128:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid request_id.",
        )
    cancelled = ai_orchestrator.cancel_request(clean_id)
    return {"request_id": clean_id, "cancelled": cancelled}


@router.post(
    "/generate",
    response_model=InferenceGenerateResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit(max_requests=30, window_seconds=60, scope="ai_generate"))],
)
async def generate_sync(
    payload: InferenceGenerateRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    _quota=Depends(enforce_monthly_token_quota),
) -> InferenceGenerateResponse:
    req_id = (request.headers.get("X-Correlation-ID") or "").strip() or f"gen-{uuid.uuid4().hex[:12]}"
    try:
        content, reasoning_content, metrics = await ai_orchestrator.generate_with_reasoning(
            payload, request_id=req_id
        )
        usage_tracker.record(
            user_id=str(current_user.id),
            model_slug=metrics.model_slug,
            upstream_model=metrics.upstream_model,
            prompt_tokens=metrics.prompt_tokens,
            completion_tokens=metrics.completion_tokens or metrics.estimated_tokens,
            reasoning_tokens=metrics.reasoning_tokens,
            total_latency_ms=metrics.total_latency_ms,
            continuation_count=metrics.continuation_count,
            finish_reason=metrics.finish_reason,
            request_id=req_id,
        )
        return InferenceGenerateResponse(
            content=content,
            reasoning_content=reasoning_content,
            metrics=metrics,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except InferenceConfigurationError as exc:
        safe_msg = redact_secrets(exc.message, [ai_client._get_nvidia_api_key()])
        code_val = exc.code.value
        http_status = (
            status.HTTP_429_TOO_MANY_REQUESTS
            if code_val == "RATE_LIMIT_EXCEEDED"
            else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        raise HTTPException(status_code=http_status, detail=safe_msg) from exc
    except Exception as exc:
        safe_msg = redact_secrets(str(exc), [ai_client._get_nvidia_api_key()])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"AI engine inference failure: {safe_msg}",
        ) from exc


@router.post(
    "/stream",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit(max_requests=30, window_seconds=60, scope="ai_stream"))],
)
async def generate_sse_stream(
    payload: InferenceGenerateRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    _quota=Depends(enforce_monthly_token_quota),
) -> StreamingResponse:
    if (payload.model_slug or "").strip().lower() not in ("", "auto"):
        try:
            model_registry.get_model(payload.model_slug)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    req_id = (request.headers.get("X-Correlation-ID") or "").strip() or f"sse-{uuid.uuid4().hex[:12]}"
    user_id_str = str(current_user.id)

    async def event_publisher() -> AsyncGenerator[str, None]:
        try:
            async for packet in ai_orchestrator.stream_with_fallback(payload, request_id=req_id):
                if await request.is_disconnected():
                    ai_orchestrator.cancel_request(req_id)
                    break
                if packet.get("event") == "done" and isinstance(packet.get("data"), dict):
                    d = packet["data"]
                    usage_tracker.record(
                        user_id=user_id_str,
                        model_slug=str(d.get("model_slug") or payload.model_slug),
                        upstream_model=str(d.get("upstream_model") or ""),
                        prompt_tokens=int(d.get("prompt_tokens") or 0),
                        completion_tokens=int(d.get("completion_tokens") or d.get("estimated_tokens") or 0),
                        reasoning_tokens=int(d.get("reasoning_tokens") or 0),
                        total_latency_ms=float(d.get("total_latency_ms") or 0.0),
                        continuation_count=int(d.get("continuation_count") or 0),
                        finish_reason=str(d.get("finish_reason") or "stop"),
                        request_id=req_id,
                    )
                yield f"event: {packet['event']}\ndata: {json.dumps(packet['data'])}\n\n"
        except InferenceConfigurationError as exc:
            safe_msg = redact_secrets(exc.message, [ai_client._get_nvidia_api_key()])
            yield f"event: error\ndata: {json.dumps({'code': exc.code.value, 'error': safe_msg, 'request_id': req_id})}\n\n"
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), [ai_client._get_nvidia_api_key()])
            yield f"event: error\ndata: {json.dumps({'error': safe_msg, 'request_id': req_id})}\n\n"

    return StreamingResponse(
        event_publisher(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Lumo-Request-Id": req_id,
        },
    )
