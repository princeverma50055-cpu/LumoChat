from __future__ import annotations

import hmac
import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from app.ai.model_fallback_router import call_provider_model
from app.ai.model_metrics_store import load_models_config, model_metrics_store

router = APIRouter(prefix="/admin/models", tags=["LUMO Admin Model Control"])


def _verify_admin_password(x_admin_password: Optional[str]) -> None:
    expected = os.getenv("ADMIN_PANEL_PASSWORD", "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="ADMIN_PANEL_PASSWORD is not configured on the server.",
        )
    provided = (x_admin_password or "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid admin password.")


class ToggleModelRequest(BaseModel):
    model_key: str = Field(..., min_length=2, max_length=120)
    enabled: bool


class AdminNemotronPromptRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16_000)


@router.get("/overview")
async def admin_models_overview(
    x_admin_password: Optional[str] = Header(default=None, alias="X-Admin-Password"),
) -> Dict[str, Any]:
    _verify_admin_password(x_admin_password)
    cfg = load_models_config()
    metrics = await model_metrics_store.get_all_metrics()

    modes_out: List[Dict[str, Any]] = []
    for slug, m_cfg in (cfg.get("modes") or {}).items():
        enriched = []
        for item in m_cfg.get("models") or []:
            st = metrics.get(item["key"], {"requests": 0, "errors": 0, "enabled": item.get("enabled", True), "last_error": ""})
            enriched.append({**item, **st})
        modes_out.append({
            "slug": slug,
            "display_name": m_cfg.get("display_name", slug),
            "daily_limit": m_cfg.get("daily_limit", 10),
            "models": enriched,
        })

    admin_only_out = []
    for item in cfg.get("admin_only_models") or []:
        st = metrics.get(item["key"], {"requests": 0, "errors": 0, "enabled": item.get("enabled", True), "last_error": ""})
        admin_only_out.append({**item, **st})

    return {"ok": True, "modes": modes_out, "admin_only_models": admin_only_out}


@router.post("/toggle")
async def admin_toggle_model(
    payload: ToggleModelRequest,
    x_admin_password: Optional[str] = Header(default=None, alias="X-Admin-Password"),
) -> Dict[str, Any]:
    _verify_admin_password(x_admin_password)
    res = await model_metrics_store.set_model_enabled(payload.model_key, payload.enabled)
    return {"ok": True, **res}


@router.post("/nemotron-admin-run")
async def run_admin_only_nemotron(
    payload: AdminNemotronPromptRequest,
    x_admin_password: Optional[str] = Header(default=None, alias="X-Admin-Password"),
) -> Dict[str, Any]:
    """
    Admin-only endpoint for NVIDIA Nemotron 3 Ultra (nvidia/nemotron-3-ultra-550b-a55b).
    Never exposed in public fallback chains.
    """
    _verify_admin_password(x_admin_password)
    key = "admin_nvidia_nemotron_3_ultra"
    model_id = "nvidia/nemotron-3-ultra-550b-a55b"

    metrics = await model_metrics_store.get_all_metrics()
    if key in metrics and not metrics[key]["enabled"]:
        raise HTTPException(status_code=403, detail="NVIDIA Nemotron 3 Ultra is currently toggled OFF in Admin Panel.")

    text, code, err = await call_provider_model(
        provider="nvidia",
        model_id=model_id,
        messages=[{"role": "user", "content": payload.prompt}],
    )
    await model_metrics_store.record_attempt(key, success=bool(text), error_msg=err)
    if not text:
        raise HTTPException(status_code=code or 503, detail=err or "Nemotron call failed")
    return {"ok": True, "model_id": model_id, "content": text}
