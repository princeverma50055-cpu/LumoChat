from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.registry import model_registry
from app.core.config import get_settings
from app.db.session import get_db_session

router = APIRouter(tags=["System Health & Capabilities"])


async def _compute_health(session: AsyncSession) -> dict:
    cfg = get_settings()
    try:
        await session.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database connectivity check failed: {exc}",
        ) from exc

    inf_backend = cfg.LUMO_INFERENCE_BACKEND.strip().lower() or "unconfigured"
    inf_configured = bool(cfg.LUMO_INFERENCE_BASE_URL.strip())
    inference_status = "OPERATIONAL" if inf_configured else "MODEL_NOT_CONFIGURED"

    billing_configured = bool(cfg.RAZORPAY_KEY_ID.strip() and cfg.RAZORPAY_KEY_SECRET.strip())
    billing_status = "OPERATIONAL" if billing_configured else "PAYMENT_PROVIDER_NOT_CONFIGURED"

    search_status = "OPERATIONAL" if cfg.LUMO_SEARXNG_URL.strip() else "NOT_CONFIGURED"
    embedding_status = "OPERATIONAL" if cfg.LUMO_EMBEDDING_URL.strip() else "EMBEDDING_NOT_CONFIGURED"
    sandbox_status = (
        "OPERATIONAL"
        if (cfg.CODE_SANDBOX_ENABLED and cfg.CODE_SANDBOX_RUNNER_URL.strip())
        else "SANDBOX_NOT_CONFIGURED"
    )

    return {
        "status": "healthy" if (db_status == "connected" and inf_configured) else "degraded",
        "database": db_status,
        "inference_backend": inf_backend if inf_configured else "unconfigured",
        "inference_status": inference_status,
        "embedding_status": embedding_status,
        "billing_status": billing_status,
        "search_status": search_status,
        "sandbox_status": sandbox_status,
        "default_model": model_registry.get_default_model().slug,
        "registered_models": len(model_registry.list_models()),
    }


@router.get("/system/health", status_code=status.HTTP_200_OK)
@router.get("/health", status_code=status.HTTP_200_OK)
async def health_check(session: AsyncSession = Depends(get_db_session)) -> dict:
    return await _compute_health(session)
