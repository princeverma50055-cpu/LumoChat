from __future__ import annotations

import os
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.client import ai_client
from app.ai.registry import model_registry
from app.ai.voice_mode import voice_engine
from app.core.config import get_settings
from app.db.session import get_db_session
from app.search.engine import lumo_search_engine

router = APIRouter(tags=["System Health & Capabilities"])


async def _compute_health(session: AsyncSession, strict_db: bool = False) -> dict:
    cfg = get_settings()
    db_error: str | None = None
    try:
        await session.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception as exc:
        db_status = "unreachable"
        db_error = str(exc)[:200]
        if strict_db:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Database connectivity check failed: {exc}",
            ) from exc

    inf_configured = ai_client.is_configured()
    inf_backend = ai_client.resolve_backend_type().value
    inference_status = "OPERATIONAL" if inf_configured else "MODEL_NOT_CONFIGURED"

    billing_configured = bool(
        cfg.RAZORPAY_KEY_ID.strip() and cfg.RAZORPAY_KEY_SECRET.strip()
    )
    billing_status = (
        "OPERATIONAL" if billing_configured else "PAYMENT_PROVIDER_NOT_CONFIGURED"
    )

    search_provider = lumo_search_engine.active_provider()
    search_status = "OPERATIONAL" if search_provider else "NOT_CONFIGURED"
    embedding_status = (
        "OPERATIONAL" if cfg.LUMO_EMBEDDING_URL.strip() else "EMBEDDING_NOT_CONFIGURED"
    )
    sandbox_status = (
        "OPERATIONAL"
        if (cfg.CODE_SANDBOX_ENABLED and cfg.CODE_SANDBOX_RUNNER_URL.strip())
        else "SANDBOX_NOT_CONFIGURED"
    )
    voice_info = voice_engine.get_readiness()
    vision_model = (
        os.getenv("NVIDIA_VISION_MODEL_ID", "nvidia/nemotron-3.5-super-vl-120b-a12b").strip()
        or "nvidia/nemotron-3.5-super-vl-120b-a12b"
    )

    overall_healthy = db_status == "connected" and inf_configured
    payload = {
        "status": "healthy" if overall_healthy else "degraded",
        "process": "up",
        "database": db_status,
        "inference_backend": inf_backend,
        "inference_status": inference_status,
        "vision_model": vision_model,
        "voice_tts_engine": voice_info.get("tts_engine"),
        "embedding_status": embedding_status,
        "billing_status": billing_status,
        "search_status": search_status,
        "search_provider": search_provider,
        "sandbox_status": sandbox_status,
        "default_model": model_registry.get_default_model().slug,
        "registered_models": len(model_registry.list_models()),
    }
    if db_error:
        payload["database_error"] = db_error
    return payload


@router.get("/system/health", status_code=status.HTTP_200_OK)
@router.get("/health", status_code=status.HTTP_200_OK)
async def health_check(session: AsyncSession = Depends(get_db_session)) -> dict:
    """
    Liveness + component status endpoint. Always returns HTTP 200 while the FastAPI
    process is alive so Render does not crash-loop the instance during Neon DB wakeups.
    """
    return await _compute_health(session, strict_db=False)


@router.get("/system/ready", status_code=status.HTTP_200_OK)
async def readiness_check(session: AsyncSession = Depends(get_db_session)) -> dict:
    """Strict readiness probe returning 503 if PostgreSQL is unreachable."""
    return await _compute_health(session, strict_db=True)
