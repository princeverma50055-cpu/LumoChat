"""First-party LUMO Pro inference router (external AI providers removed).

Replaces the legacy multi-provider fallback router. All runtime generation is routed
exclusively to our self-hosted `lumo-pro` foundation model via `lumo_inference_adapter`.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from app.ai.lumo_adapter import (
    OFFICIAL_MODEL_ID,
    LumoInferenceUnavailableError,
    lumo_inference_adapter,
)

logger = logging.getLogger("lumo.ai.router")

ALLOWED_PUBLIC_MODES = (OFFICIAL_MODEL_ID,)


def is_retryable_status(status_code: Optional[int]) -> bool:
    if status_code is None:
        return False
    return status_code == 429 or (500 <= status_code <= 599)


async def get_ordered_candidates(mode_slug: str) -> List[Dict[str, Any]]:
    """Return solely the official local `lumo-pro` runtime descriptor."""
    clean = (mode_slug or "").strip().lower()
    if clean not in ("", "auto", OFFICIAL_MODEL_ID):
        return []
    status = lumo_inference_adapter.get_model_status()
    meta = lumo_inference_adapter.get_model_metadata()
    return [
        {
            "key": OFFICIAL_MODEL_ID,
            "provider": "local_lumo_foundation",
            "model_id": OFFICIAL_MODEL_ID,
            "label": "LUMO Pro (Self-Hosted)",
            "model_version": meta.get("model_version"),
            "available": status.get("available", False),
            "status_code": status.get("status_code"),
        }
    ]


async def call_provider_model(
    *,
    provider: str,
    model_id: str,
    messages: List[Dict[str, Any]],
    timeout_seconds: float = 60.0,
) -> Tuple[Optional[str], Optional[int], str]:
    """External third-party providers are permanently disabled.

    Only `provider="local_lumo_foundation"` with `model_id="lumo-pro"` is permitted.
    """
    prov = (provider or "").strip().lower()
    if prov != "local_lumo_foundation" or (model_id or "").strip().lower() != OFFICIAL_MODEL_ID:
        return (
            None,
            403,
            f"EXTERNAL_PROVIDER_DISABLED: Provider '{provider}' / model '{model_id}' is forbidden. "
            "Only self-hosted 'lumo-pro' is allowed.",
        )

    normalized = [
        {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
        for m in messages
    ]
    try:
        text, _metrics = await lumo_inference_adapter.generate(
            messages=normalized,
            request_id=f"local-{uuid.uuid4().hex[:12]}",
            timeout_sec=timeout_seconds,
        )
        return text, 200, ""
    except LumoInferenceUnavailableError as exc:
        return None, exc.http_status, f"{exc.status_code}: {exc.message}"
    except Exception as exc:
        logger.exception("Local LUMO Pro inference error")
        return None, 500, str(exc)[:200]


async def execute_mode_with_fallback(
    *,
    mode_slug: str,
    user_id: str,
    messages: List[Dict[str, Any]],
    invoker: Optional[Callable[..., Awaitable[Tuple[Optional[str], Optional[int], str]]]] = None,
) -> Dict[str, Any]:
    """Route chat completion strictly to the single self-hosted `lumo-pro` model."""
    clean_mode = (mode_slug or "").strip().lower()
    if clean_mode in ("", "auto"):
        clean_mode = OFFICIAL_MODEL_ID

    if clean_mode != OFFICIAL_MODEL_ID:
        return {
            "ok": False,
            "status_code": 400,
            "error_code": "UNSUPPORTED_MODEL",
            "error": (
                f"Model '{mode_slug}' is no longer active. "
                f"Use the single official self-hosted model '{OFFICIAL_MODEL_ID}'."
            ),
            "attempts": [],
        }

    normalized = [
        {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
        for m in messages
    ]
    req_id = f"route-{uuid.uuid4().hex[:12]}"

    if invoker is not None:
        text, code, err = await invoker(
            provider="local_lumo_foundation",
            model_id=OFFICIAL_MODEL_ID,
            messages=normalized,
        )
        if text is not None and (code is None or code < 400):
            return {
                "ok": True,
                "status_code": 200,
                "mode": OFFICIAL_MODEL_ID,
                "used_model_key": OFFICIAL_MODEL_ID,
                "used_model_label": "LUMO Pro (Self-Hosted)",
                "used_model_id": OFFICIAL_MODEL_ID,
                "content": text,
                "attempts": [{"key": OFFICIAL_MODEL_ID, "status": "ok", "http_status": code or 200}],
            }
        return {
            "ok": False,
            "status_code": code or 503,
            "error_code": "INFERENCE_SERVER_UNAVAILABLE",
            "error": err or "Self-hosted LUMO Pro inference failed.",
            "attempts": [{"key": OFFICIAL_MODEL_ID, "status": "failed", "http_status": code, "error": err}],
        }

    try:
        text, metrics = await lumo_inference_adapter.generate(
            messages=normalized,
            request_id=req_id,
        )
        logger.info("lumo_pro_routed_ok user_id=%s request_id=%s", user_id, req_id)
        return {
            "ok": True,
            "status_code": 200,
            "mode": OFFICIAL_MODEL_ID,
            "used_model_key": OFFICIAL_MODEL_ID,
            "used_model_label": "LUMO Pro (Self-Hosted)",
            "used_model_id": OFFICIAL_MODEL_ID,
            "content": text,
            "metrics": metrics.to_dict(),
            "attempts": [{"key": OFFICIAL_MODEL_ID, "status": "ok", "http_status": 200}],
        }
    except LumoInferenceUnavailableError as exc:
        return {
            "ok": False,
            "status_code": exc.http_status,
            "error_code": exc.status_code,
            "error": exc.message,
            "attempts": [
                {
                    "key": OFFICIAL_MODEL_ID,
                    "status": "unavailable",
                    "status_code": exc.status_code,
                    "error": exc.message,
                }
            ],
        }
    except ValueError as exc:
        return {
            "ok": False,
            "status_code": 400,
            "error_code": "INVALID_REQUEST",
            "error": str(exc),
            "attempts": [],
        }
