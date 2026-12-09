from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import httpx
import pytest
from fastapi import Depends, FastAPI, HTTPException, status

from app.ai.client import ai_client
from app.ai.telemetry import usage_tracker
from app.api.dependencies.auth import get_current_user
from app.api.dependencies.quota import enforce_monthly_token_quota
from app.api.dependencies.rate_limit import rate_limit, reset_in_memory_rate_limits
from app.api.routers import ai as ai_router_module
from backend.app.core.contracts import (
    InferenceBackendType,
    InferenceRequestContract,
    InferenceResponseContract,
)


def _make_test_app() -> FastAPI:
    test_app = FastAPI()
    test_app.include_router(ai_router_module.router)
    return test_app


def _fake_user() -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid.UUID("00000000-0000-0000-0000-000000000042"),
        tenant_id=uuid.UUID("00000000-0000-0000-0000-000000000001"),
        email="prince@projectxhub.in",
        role="owner",
        is_active=True,
    )


@pytest.mark.asyncio
async def test_ai_endpoints_require_auth_401() -> None:
    reset_in_memory_rate_limits()
    app = _make_test_app()

    async def reject_unauth():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")

    app.dependency_overrides[get_current_user] = reject_unauth

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        r1 = await ac.post("/api/v1/ai/generate", json={"model_slug": "lumo-lite", "prompt": "hi"})
        r2 = await ac.post("/api/v1/ai/stream", json={"model_slug": "lumo-lite", "prompt": "hi"})
        r3 = await ac.post("/api/v1/ai/cancel/req-123")
        r4 = await ac.get("/api/v1/ai/usage")

    assert r1.status_code == 401
    assert r2.status_code == 401
    assert r3.status_code == 401
    assert r4.status_code == 401


@pytest.mark.asyncio
async def test_ai_endpoints_enforce_quota_402() -> None:
    reset_in_memory_rate_limits()
    app = _make_test_app()
    app.dependency_overrides[get_current_user] = _fake_user

    async def quota_exceeded():
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail="Monthly token quota exhausted.")

    app.dependency_overrides[enforce_monthly_token_quota] = quota_exceeded

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        r1 = await ac.post("/api/v1/ai/generate", json={"model_slug": "lumo-pro", "prompt": "hello"})
        r2 = await ac.post("/api/v1/ai/stream", json={"model_slug": "lumo-pro", "prompt": "hello"})

    assert r1.status_code == 402
    assert r2.status_code == 402


@pytest.mark.asyncio
async def test_rate_limiter_enforces_429_with_retry_after() -> None:
    reset_in_memory_rate_limits()
    limited_app = FastAPI()

    @limited_app.get("/ping", dependencies=[Depends(rate_limit(max_requests=2, window_seconds=60, scope="test_rl"))])
    async def ping():
        return {"ok": True}

    transport = httpx.ASGITransport(app=limited_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        assert (await ac.get("/ping")).status_code == 200
        assert (await ac.get("/ping")).status_code == 200
        blocked = await ac.get("/ping")
        assert blocked.status_code == 429
        assert "retry-after" in {k.lower() for k in blocked.headers.keys()}


@pytest.mark.asyncio
async def test_generate_stream_cancel_usage_and_zero_key_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_in_memory_rate_limits()
    usage_tracker.reset()
    fake_secret = "nvapi-SuperSecretKeyMustNeverLeak9999"
    monkeypatch.setenv("NVIDIA_API_KEY", fake_secret)

    def ok_transport(req: InferenceRequestContract) -> InferenceResponseContract:
        return InferenceResponseContract(
            request_id=req.request_id,
            model_id=req.model_id,
            backend=InferenceBackendType.NVIDIA_NIM,
            content="Verified production answer.",
            reasoning_content="Internal reasoning step.",
            prompt_tokens=18,
            completion_tokens=7,
            total_tokens=25,
            finish_reason="stop",
        )

    monkeypatch.setattr(ai_client, "_test_transport", ok_transport)

    app = _make_test_app()
    app.dependency_overrides[get_current_user] = _fake_user
    app.dependency_overrides[enforce_monthly_token_quota] = lambda: None

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        gen_res = await ac.post(
            "/api/v1/ai/generate",
            json={"model_slug": "lumo-pro", "prompt": "Explain Redis"},
            headers={"X-Correlation-ID": "req-gen-1"},
        )
        assert gen_res.status_code == 200
        body = gen_res.json()
        assert "Verified production answer." in body["content"]
        assert "Internal reasoning step." in body["reasoning_content"]
        assert fake_secret not in json.dumps(body)

        sse_res = await ac.post(
            "/api/v1/ai/stream",
            json={"model_slug": "lumo-lite", "prompt": "Hi"},
            headers={"X-Correlation-ID": "req-sse-1"},
        )
        assert sse_res.status_code == 200
        assert sse_res.headers.get("x-lumo-request-id") == "req-sse-1"
        assert "event: reasoning" in sse_res.text
        assert "event: token" in sse_res.text
        assert "event: done" in sse_res.text
        assert fake_secret not in sse_res.text

        cancel_res = await ac.post("/api/v1/ai/cancel/req-stop-99")
        assert cancel_res.status_code == 200
        assert cancel_res.json() == {"request_id": "req-stop-99", "cancelled": True}
        assert ai_client.is_cancelled("req-stop-99") is True

        usage_res = await ac.get("/api/v1/ai/usage")
        assert usage_res.status_code == 200
        u_data = usage_res.json()
        assert u_data["total_requests"] == 2
        assert u_data["by_tier"]["lumo-pro"]["requests"] == 1
        assert u_data["by_tier"]["lumo-lite"]["requests"] == 1
        assert fake_secret not in json.dumps(u_data)

        def leaking_transport(req: InferenceRequestContract) -> InferenceResponseContract:
            raise RuntimeError(f"Connection failed with key {fake_secret}")

        monkeypatch.setattr(ai_client, "_test_transport", leaking_transport)
        err_res = await ac.post("/api/v1/ai/generate", json={"model_slug": "lumo-pro", "prompt": "fail"})
        assert err_res.status_code in (502, 503)
        assert fake_secret not in err_res.text
