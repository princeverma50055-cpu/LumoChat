from __future__ import annotations

import logging
import os
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import httpx

from app.ai.model_metrics_store import load_models_config, model_metrics_store

logger = logging.getLogger("lumo.ai.fallback_router")

ALLOWED_PUBLIC_MODES = ("lumo-lite", "lumo-pro", "lumo-pro-ultra")


def is_retryable_status(status_code: Optional[int]) -> bool:
    if status_code is None:
        return True
    return status_code == 429 or (500 <= status_code <= 599)


async def get_ordered_candidates(mode_slug: str) -> List[Dict[str, Any]]:
    """
    Returns ordered enabled models for one of the 3 public modes ONLY.
    NVIDIA Nemotron 3 Ultra (admin_only_models) is NEVER included here.
    """
    if mode_slug not in ALLOWED_PUBLIC_MODES:
        return []
    cfg = load_models_config()
    mode_cfg = (cfg.get("modes") or {}).get(mode_slug) or {}
    metrics = await model_metrics_store.get_all_metrics()

    out: List[Dict[str, Any]] = []
    for item in mode_cfg.get("models") or []:
        key = str(item["key"])
        # Admin toggle overrides default enabled flag
        enabled = metrics[key]["enabled"] if key in metrics else bool(item.get("enabled", True))
        if not enabled:
            continue
        out.append(dict(item))
    return out


async def call_provider_model(
    *,
    provider: str,
    model_id: str,
    messages: List[Dict[str, Any]],
    timeout_seconds: float = 25.0,
) -> Tuple[Optional[str], Optional[int], str]:
    """
    Calls the configured upstream provider using SERVER-ONLY environment secrets.
    Returns (text_or_none, http_status_or_none, error_message).
    """
    if not model_id or model_id.startswith("SET_OFFICIAL_ID_FROM_DOCS:"):
        return None, 503, f"Model ID not verified yet in models_config.json ({model_id})"

    prov = provider.strip().lower()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds)) as client:
            if prov == "groq":
                key = os.getenv("GROQ_API_KEY", "").strip()
                if not key:
                    return None, 503, "GROQ_API_KEY not set on server"
                r = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={"model": model_id, "messages": messages},
                )
            elif prov == "openrouter":
                key = os.getenv("OPENROUTER_API_KEY", "").strip()
                if not key:
                    return None, 503, "OPENROUTER_API_KEY not set on server"
                r = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={"model": model_id, "messages": messages},
                )
            elif prov == "nvidia":
                key = os.getenv("NVIDIA_API_KEY", "").strip()
                if not key:
                    return None, 503, "NVIDIA_API_KEY not set on server"
                r = await client.post(
                    "https://integrate.api.nvidia.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={"model": model_id, "messages": messages},
                )
            elif prov == "cloudflare":
                acc = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
                tok = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
                if not acc or not tok:
                    return None, 503, "CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN not set on server"
                r = await client.post(
                    f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{model_id}",
                    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                    json={"messages": messages},
                )
            elif prov == "gemini":
                key = os.getenv("GEMINI_API_KEY", "").strip()
                if not key:
                    return None, 503, "GEMINI_API_KEY not set on server"
                prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
                r = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent",
                    params={"key": key},
                    headers={"Content-Type": "application/json"},
                    json={"contents": [{"parts": [{"text": prompt_text}]}]},
                )
            else:
                return None, 500, f"Unsupported provider: {prov}"

        if r.status_code >= 400:
            return None, r.status_code, f"HTTP {r.status_code}: {r.text[:160]}"

        data = r.json()
        if prov == "gemini":
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            text = "".join(str(p.get("text") or "") for p in parts).strip()
            return (text or None), 200, ("" if text else "Empty Gemini response")
        if prov == "cloudflare":
            res = data.get("result") or {}
            text = str(res.get("response") or "").strip()
            return (text or None), 200, ("" if text else "Empty Cloudflare response")

        choices = data.get("choices") or []
        text = str(((choices[0].get("message") or {}).get("content") or "")).strip() if choices else ""
        return (text or None), 200, ("" if text else "Empty completion")
    except httpx.TimeoutException:
        return None, 504, "Upstream provider timeout"
    except Exception as exc:
        return None, 502, str(exc)[:180]


async def execute_mode_with_fallback(
    *,
    mode_slug: str,
    user_id: str,
    messages: List[Dict[str, Any]],
    invoker: Optional[Callable[..., Awaitable[Tuple[Optional[str], Optional[int], str]]]] = None,
) -> Dict[str, Any]:
    """
    Executes a public mode in exact configured order:
      1. Enforces per-user daily IST quota (Lite 30, Pro 20, Pro Ultra 10)
      2. Tries enabled models in exact order; falls back automatically on 429, 5xx, or timeout
      3. Records per-model requests & errors for the Admin panel
    """
    allowed, used, limit = await model_metrics_store.check_and_consume_daily_quota(
        user_id=user_id, mode_slug=mode_slug
    )
    if not allowed:
        return {
            "ok": False,
            "status_code": 429,
            "error": f"Daily limit reached for {mode_slug} ({used}/{limit} today in IST).",
            "attempts": [],
        }

    candidates = await get_ordered_candidates(mode_slug)
    if not candidates:
        return {
            "ok": False,
            "status_code": 503,
            "error": f"No enabled models available for {mode_slug}.",
            "attempts": [],
        }

    caller = invoker or call_provider_model
    attempts: List[Dict[str, Any]] = []

    for item in candidates:
        key = str(item["key"])
        text, code, err = await caller(
            provider=str(item["provider"]),
            model_id=str(item["model_id"]),
            messages=messages,
        )
        if text is not None and (code is None or code < 400):
            await model_metrics_store.record_attempt(key, success=True)
            attempts.append({"key": key, "model_id": item["model_id"], "status": "ok", "http_status": code or 200})
            return {
                "ok": True,
                "status_code": 200,
                "mode": mode_slug,
                "used_model_key": key,
                "used_model_label": item["label"],
                "used_model_id": item["model_id"],
                "content": text,
                "quota": {"used": used, "limit": limit},
                "attempts": attempts,
            }

        await model_metrics_store.record_attempt(key, success=False, error_msg=err)
        attempts.append({"key": key, "model_id": item["model_id"], "status": "failed", "http_status": code, "error": err})
        if not is_retryable_status(code):
            break

    return {
        "ok": False,
        "status_code": 503,
        "error": f"All fallback models failed for {mode_slug}.",
        "quota": {"used": used, "limit": limit},
        "attempts": attempts,
    }
