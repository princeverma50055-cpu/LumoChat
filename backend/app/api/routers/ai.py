from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.lumo_adapter import (
    OFFICIAL_MODEL_ID,
    LumoInferenceUnavailableError,
    lumo_inference_adapter,
)
from app.ai.registry import AIModelConfig, model_registry
from app.ai.telemetry import hardware_telemetry, usage_tracker
from app.api.dependencies.auth import get_current_user, require_roles
from app.api.dependencies.quota import enforce_monthly_token_quota
from app.api.dependencies.rate_limit import rate_limit
from app.models.core import User
from app.schemas.ai import AIModelOut, InferenceGenerateRequest, InferenceGenerateResponse

logger = logging.getLogger("lumo.api.ai")

router = APIRouter(prefix="/api/v1/ai", tags=["LUMO Pro Foundation Engine"])


class AdminModelLoadRequest(BaseModel):
    checkpoint_path: Optional[str] = Field(default=None, max_length=512)
    tokenizer_path: Optional[str] = Field(default=None, max_length=512)


def _extract_messages_from_payload(payload: InferenceGenerateRequest) -> List[Dict[str, str]]:
    """Normalize prompt / conversation history / system instructions cleanly."""
    messages: List[Dict[str, str]] = []
    system_prompt = getattr(payload, "system_prompt", None) or getattr(payload, "system", None)
    if isinstance(system_prompt, str) and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    raw_messages = getattr(payload, "messages", None)
    if isinstance(raw_messages, list) and raw_messages:
        for item in raw_messages:
            if isinstance(item, dict):
                role = str(item.get("role") or "user").strip().lower()
                content = str(item.get("content") or "")
            else:
                role = str(getattr(item, "role", "user")).strip().lower()
                content = str(getattr(item, "content", ""))
            if role not in {"system", "user", "assistant", "tool_call", "tool_result"}:
                role = "user"
            if content.strip():
                messages.append({"role": role, "content": content})

    raw_prompt = getattr(payload, "prompt", None)
    if isinstance(raw_prompt, str) and raw_prompt.strip():
        if not messages or messages[-1]["role"] != "user" or messages[-1]["content"] != raw_prompt.strip():
            messages.append({"role": "user", "content": raw_prompt.strip()})

    if not messages:
        raise ValueError("Request must include non-empty 'messages' or 'prompt'.")
    return messages


def _validate_official_model_slug(requested_slug: Optional[str]) -> AIModelConfig:
    try:
        return model_registry.get_model(requested_slug or OFFICIAL_MODEL_ID)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


def _to_out(m: AIModelConfig, live_status: Dict[str, Any], live_meta: Dict[str, Any]) -> AIModelOut:
    status_code = str(live_status.get("status_code") or "MODEL_NOT_CONFIGURED")
    available = bool(live_status.get("available"))
    ctx_window = int(live_meta.get("context_window") or m.context_window)
    max_gen = int(live_meta.get("max_generation_length") or m.max_output_tokens)
    model_version = str(live_meta.get("model_version") or m.model_version)
    capabilities = list(live_meta.get("supported_capabilities") or [])

    return AIModelOut(
        slug=m.slug,
        display_name=m.display_name,
        provider_type=m.provider_type,
        upstream_model_id=model_version,
        context_window=ctx_window,
        max_output_tokens=max_gen,
        enforce_tier_output_cap=True,
        target_lines=m.target_lines,
        allowed_thinking_modes=m.allowed_thinking_modes,
        default_thinking_mode=m.default_thinking_mode,
        checkpoint_mapping=str(live_meta.get("checkpoint_path") or m.checkpoint_mapping),
        model_version=model_version,
        supported_tasks=capabilities,
        hardware_requirements=m.hardware_requirements,
        usage_limits=m.usage_limits,
        unlimited_product_mode=False,
        supports_chunk_continuation=False,
        is_official_profile=True,
        shared_checkpoint_disclosure=m.shared_checkpoint_disclosure,
        availability="READY" if available else status_code,
        health_status=status_code,
        supports_vision=False,
        supports_tools=False,
        is_default=True,
    )


@router.get("/models", response_model=List[AIModelOut], status_code=status.HTTP_200_OK)
async def list_registered_models(official_only: bool = True) -> List[AIModelOut]:
    """Return strictly the single official `lumo-pro` model with truthful readiness status."""
    _ = official_only
    live_status = await asyncio.to_thread(lumo_inference_adapter.get_model_status)
    live_meta = await asyncio.to_thread(lumo_inference_adapter.get_model_metadata)
    return [_to_out(m, live_status, live_meta) for m in model_registry.list_official_profiles()]


@router.get("/status", status_code=status.HTTP_200_OK)
async def get_lumo_model_status() -> Dict[str, Any]:
    """Public non-sensitive status of the self-hosted LUMO Pro foundation model."""
    live_status = await asyncio.to_thread(lumo_inference_adapter.get_model_status)
    live_meta = await asyncio.to_thread(lumo_inference_adapter.get_model_metadata)
    return {
        "model_id": OFFICIAL_MODEL_ID,
        "status": live_status,
        "metadata": {
            "model_version": live_meta.get("model_version"),
            "architecture": live_meta.get("architecture"),
            "parameter_count": live_meta.get("parameter_count"),
            "context_window": live_meta.get("context_window"),
            "max_generation_length": live_meta.get("max_generation_length"),
            "tokenizer_version": live_meta.get("tokenizer_version"),
            "checkpoint_status": live_meta.get("checkpoint_status"),
            "training_status": live_meta.get("training_status"),
            "availability_status": live_meta.get("availability_status"),
            "supported_capabilities": live_meta.get("supported_capabilities", []),
        },
    }


@router.post("/model/load", status_code=status.HTTP_200_OK)
async def admin_load_lumo_model(
    body: AdminModelLoadRequest,
    admin_user: User = Depends(require_roles("admin", "owner")),
) -> Dict[str, Any]:
    """Admin-only endpoint to load a verified local LUMO Pro checkpoint."""
    try:
        result = await asyncio.to_thread(
            lumo_inference_adapter.load_model,
            body.checkpoint_path,
            body.tokenizer_path,
        )
        logger.info("admin_loaded_lumo_pro admin_id=%s status=%s", admin_user.id, result["status_code"])
        return result
    except LumoInferenceUnavailableError as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.to_dict()) from exc


@router.post("/model/unload", status_code=status.HTTP_200_OK)
async def admin_unload_lumo_model(
    admin_user: User = Depends(require_roles("admin", "owner")),
) -> Dict[str, Any]:
    """Admin-only endpoint to unload local LUMO Pro weights from memory."""
    result = await asyncio.to_thread(lumo_inference_adapter.unload_model)
    logger.info("admin_unloaded_lumo_pro admin_id=%s", admin_user.id)
    return result


@router.get("/telemetry", status_code=status.HTTP_200_OK)
async def get_engine_telemetry(
    _admin: User = Depends(require_roles("admin", "owner")),
) -> Dict[str, Any]:
    """Admin-only self-hosted LUMO Pro inference, usage, and hardware telemetry."""
    model_status = await asyncio.to_thread(lumo_inference_adapter.get_model_status)
    model_meta = await asyncio.to_thread(lumo_inference_adapter.get_model_metadata)
    gpu = await asyncio.to_thread(hardware_telemetry.get_gpu_telemetry)
    return {
        "engine": "LUMO Pro Self-Hosted Foundation Runtime",
        "official_model": OFFICIAL_MODEL_ID,
        "inference_status": model_status,
        "model_metadata": model_meta,
        "usage_summary": usage_tracker.get_global_summary(),
        "hardware": gpu,
    }


@router.get("/usage", status_code=status.HTTP_200_OK)
async def get_my_ai_usage(
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Return authenticated user's LUMO Pro token and request accounting summary."""
    return usage_tracker.get_user_summary(str(current_user.id))


@router.post(
    "/cancel/{request_id}",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit(max_requests=60, window_seconds=60, scope="ai_cancel"))],
)
async def cancel_generation(
    request_id: str,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Stop an in-flight local LUMO Pro generation stream cleanly."""
    clean_id = (request_id or "").strip()
    if not clean_id or len(clean_id) > 128:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid request_id.",
        )
    cancelled = lumo_inference_adapter.cancel_request(clean_id)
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
    _quota: Any = Depends(enforce_monthly_token_quota),
) -> InferenceGenerateResponse:
    model_cfg = _validate_official_model_slug(getattr(payload, "model_slug", None))
    req_id = (request.headers.get("X-Correlation-ID") or "").strip() or f"gen-{uuid.uuid4().hex[:12]}"

    try:
        messages = _extract_messages_from_payload(payload)
        max_tokens = model_cfg.resolve_max_tokens(getattr(payload, "max_tokens", None))
        content, metrics = await lumo_inference_adapter.generate(
            messages=messages,
            request_id=req_id,
            max_tokens=max_tokens,
            temperature=getattr(payload, "temperature", None),
            top_k=getattr(payload, "top_k", None),
            top_p=getattr(payload, "top_p", None),
            repetition_penalty=getattr(payload, "repetition_penalty", None),
            stop_sequences=getattr(payload, "stop", None) or getattr(payload, "stop_sequences", None),
        )
        usage_tracker.record(
            user_id=str(current_user.id),
            model_slug=metrics.model_slug,
            upstream_model=metrics.upstream_model,
            prompt_tokens=metrics.prompt_tokens,
            completion_tokens=metrics.completion_tokens,
            reasoning_tokens=0,
            total_latency_ms=metrics.total_latency_ms,
            continuation_count=0,
            finish_reason=metrics.finish_reason,
            request_id=req_id,
        )
        logger.info("audit_ai_generate user_id=%s request_id=%s status=ok", current_user.id, req_id)
        return InferenceGenerateResponse(
            content=content,
            reasoning_content=None,
            metrics=metrics.to_dict(),  # type: ignore[arg-type]
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except LumoInferenceUnavailableError as exc:
        logger.warning(
            "audit_ai_generate_unavailable user_id=%s request_id=%s code=%s",
            current_user.id,
            req_id,
            exc.status_code,
        )
        raise HTTPException(status_code=exc.http_status, detail=exc.to_dict()) from exc
    except Exception as exc:
        logger.exception("audit_ai_generate_error user_id=%s request_id=%s", current_user.id, req_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": True,
                "status_code": "INFERENCE_SERVER_UNAVAILABLE",
                "detail": f"Internal LUMO Pro inference error: {type(exc).__name__}",
            },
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
    _quota: Any = Depends(enforce_monthly_token_quota),
) -> StreamingResponse:
    model_cfg = _validate_official_model_slug(getattr(payload, "model_slug", None))
    try:
        messages = _extract_messages_from_payload(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    req_id = (request.headers.get("X-Correlation-ID") or "").strip() or f"sse-{uuid.uuid4().hex[:12]}"
    user_id_str = str(current_user.id)
    max_tokens = model_cfg.resolve_max_tokens(getattr(payload, "max_tokens", None))

    async def event_publisher() -> AsyncGenerator[str, None]:
        try:
            async for packet in lumo_inference_adapter.generate_stream(
                messages=messages,
                request_id=req_id,
                max_tokens=max_tokens,
                temperature=getattr(payload, "temperature", None),
                top_k=getattr(payload, "top_k", None),
                top_p=getattr(payload, "top_p", None),
                repetition_penalty=getattr(payload, "repetition_penalty", None),
                stop_sequences=getattr(payload, "stop", None) or getattr(payload, "stop_sequences", None),
            ):
                if await request.is_disconnected():
                    lumo_inference_adapter.cancel_request(req_id)
                    break

                if packet.get("event") == "done" and isinstance(packet.get("data"), dict):
                    d = packet["data"]
                    usage_tracker.record(
                        user_id=user_id_str,
                        model_slug=OFFICIAL_MODEL_ID,
                        upstream_model=str(d.get("upstream_model") or OFFICIAL_MODEL_ID),
                        prompt_tokens=int(d.get("prompt_tokens") or 0),
                        completion_tokens=int(d.get("completion_tokens") or 0),
                        reasoning_tokens=0,
                        total_latency_ms=float(d.get("total_latency_ms") or 0.0),
                        continuation_count=0,
                        finish_reason=str(d.get("finish_reason") or "stop"),
                        request_id=req_id,
                    )
                    logger.info("audit_ai_stream user_id=%s request_id=%s status=ok", user_id_str, req_id)

                yield f"event: {packet['event']}\ndata: {json.dumps(packet['data'])}\n\n"
        except LumoInferenceUnavailableError as exc:
            err_payload = {
                "status_code": exc.status_code,
                "error": exc.message,
                "request_id": req_id,
            }
            yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"
        except ValueError as exc:
            err_payload = {
                "status_code": "INVALID_REQUEST",
                "error": str(exc),
                "request_id": req_id,
            }
            yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"
        except Exception as exc:
            logger.exception("audit_ai_stream_error user_id=%s request_id=%s", user_id_str, req_id)
            err_payload = {
                "status_code": "INFERENCE_SERVER_UNAVAILABLE",
                "error": f"Internal LUMO Pro streaming error: {type(exc).__name__}",
                "request_id": req_id,
            }
            yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"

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
