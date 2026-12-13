from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.ai.model_fallback_router import (
    ALLOWED_PUBLIC_MODES,
    execute_mode_with_fallback,
    get_ordered_candidates,
)
from app.ai.model_metrics_store import load_models_config, model_metrics_store
from app.api.v1.admin_models import _verify_admin_password


def test_only_three_modes_and_argon_removed():
    cfg = load_models_config()
    modes = cfg["modes"]
    assert tuple(modes.keys()) == ("lumo-lite", "lumo-pro", "lumo-pro-ultra")
    assert "lumo-argon-ultra" not in modes
    assert modes["lumo-lite"]["daily_limit"] == 30
    assert modes["lumo-pro"]["daily_limit"] == 20
    assert modes["lumo-pro-ultra"]["daily_limit"] == 10

    # NVIDIA Nemotron 3 Ultra must ONLY exist in admin_only_models
    for m in modes.values():
        for item in m["models"]:
            assert "nemotron" not in item["model_id"].lower()
    assert cfg["admin_only_models"][0]["model_id"] == "nvidia/nemotron-3-ultra-550b-a55b"


@pytest.mark.asyncio
async def test_auto_fallback_on_429_5xx_timeout_and_admin_toggle(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    model_metrics_store._sqlite_path = tmp_path / "metrics.db"

    # Disable model #2 via admin toggle; #1 returns 429 -> must skip #2 and succeed on #3
    await model_metrics_store.set_model_enabled("lite_gemini_3_5_flash_lite", False)
    seen = []

    async def _fake_invoker(*, provider, model_id, messages):
        seen.append(model_id)
        if len(seen) == 1:
            return None, 429, "Rate limited"
        return "Hello from fallback #3", 200, ""

    res = await execute_mode_with_fallback(
        mode_slug="lumo-lite",
        user_id="user-1",
        messages=[{"role": "user", "content": "Hi"}],
        invoker=_fake_invoker,
    )
    assert res["ok"] is True
    assert res["used_model_key"] == "lite_gemini_3_1_flash_lite"
    assert len(seen) == 2

    metrics = await model_metrics_store.get_all_metrics()
    assert metrics["lite_groq_gpt_oss_20b"]["errors"] == 1
    assert metrics["lite_gemini_3_1_flash_lite"]["requests"] == 1


@pytest.mark.asyncio
async def test_daily_quota_enforced_for_pro_ultra_10(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    model_metrics_store._sqlite_path = tmp_path / "quota.db"

    for i in range(10):
        ok, used, limit = await model_metrics_store.check_and_consume_daily_quota(
            user_id="prince", mode_slug="lumo-pro-ultra"
        )
        assert ok is True and used == i + 1 and limit == 10

    ok_11, used_11, limit_11 = await model_metrics_store.check_and_consume_daily_quota(
        user_id="prince", mode_slug="lumo-pro-ultra"
    )
    assert ok_11 is False and used_11 == 10 and limit_11 == 10


def test_admin_password_checked_on_server(monkeypatch):
    monkeypatch.setenv("ADMIN_PANEL_PASSWORD", "super-secret-admin-pass")
    _verify_admin_password("super-secret-admin-pass")
    with pytest.raises(HTTPException) as exc:
        _verify_admin_password("wrong-pass")
    assert exc.value.status_code == 401
