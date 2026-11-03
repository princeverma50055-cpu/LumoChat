from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.registry import model_registry
from app.core.service_loader import service_registry
from app.db.session import get_db_session

router = APIRouter(prefix="/system", tags=["System Health & Capabilities"])


@router.get("/health", status_code=status.HTTP_200_OK)
async def health_check(session: AsyncSession = Depends(get_db_session)) -> dict:
    try:
        await session.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database connectivity check failed: {exc}",
        ) from exc

    return {
        "status": "healthy",
        "database": db_status,
        "default_model": model_registry.get_default_model().slug,
        "registered_models": len(model_registry.list_models()),
        "advanced_ai_domains": service_registry.summary(),
    }
