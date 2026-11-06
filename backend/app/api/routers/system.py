from __future__ import annotations

import os
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.registry import model_registry
from app.core.service_loader import service_registry
from app.db.session import get_db_session

router = APIRouter(tags=["System Health & Capabilities"])


async def _compute_health(session: AsyncSession) -> dict:
    try:
        await session.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database connectivity check failed: {exc}",
        ) from exc

    inf_backend = (
        os.getenv("LUMO_INFERENCE_BACKEND")
        or os.getenv("AI_INFERENCE_BACKEND")
        or "unconfigured"
    ).lower()
    inf_url = (
        os.getenv("LUMO_INFERENCE_URL")
        or os.getenv("LUMO_VLLM_URL")
        or os.getenv("LUMO_LLAMA_CPP_URL")
        or os.getenv("LUMO_OLLAMA_URL")
        or ""
    ).strip()
    inference_status = (
        "OPERATIONAL" if (inf_backend not in ("unconfigured", "") and inf_url) else "MODEL NOT CONFIGURED"
    )

    rzp_key = os.getenv("RAZORPAY_KEY_ID", "").strip()
    rzp_secret = os.getenv("RAZORPAY_KEY_SECRET", "").strip()
    billing_status = "OPERATIONAL" if (rzp_key and rzp_secret) else "PAYMENT PROVIDER NOT CONFIGURED"

    searxng_url = (os.getenv("LUMO_SEARXNG_URL") or os.getenv("SEARXNG_BASE_URL") or "").strip()
    search_status = "OPERATIONAL" if searxng_url else "NOT_CONFIGURED"

    return {
        "status": "healthy" if db_status == "connected" else "degraded",
        "database": db_status,
        "inference_backend": inf_backend,
        "inference_status": inference_status,
        "billing_status": billing_status,
        "search_status": search_status,
        "default_model": model_registry.get_default_model().slug,
        "registered_models": len(model_registry.list_models()),
        "advanced_ai_domains": service_registry.summary(),
    }


@router.get("/system/health", status_code=status.HTTP_200_OK)
@router.get("/health", status_code=status.HTTP_200_OK)
async def health_check(session: AsyncSession = Depends(get_db_session)) -> dict:
    return await _compute_health(session)
