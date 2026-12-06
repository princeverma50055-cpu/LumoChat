from __future__ import annotations

import os
import pytest
import pytest_asyncio
import httpx

os.environ.setdefault("LUMO_AUTO_CREATE_TABLES", "false")
os.environ.setdefault("LUMO_AUTO_SEED", "false")
os.environ.setdefault("JWT_SECRET_KEY", "ci_test_jwt_secret_key_32_characters_minimum")
os.environ.setdefault("CSRF_SECRET_KEY", "ci_test_csrf_secret_key_32_characters_minimum")

import app.ai.client as short_ai_client
import backend.app.ai.client as full_ai_client
from backend.app.core.security.passwords import hash_password, verify_password
from backend.app.main import app

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://lumo-auth-test") as ac:
        yield ac


def test_dual_import_singleton_bridge_prevents_split_brain() -> None:
    """Verifies `app.*` and `backend.app.*` resolve to the exact same singleton objects."""
    assert short_ai_client.ai_client is full_ai_client.ai_client


def test_password_hashing_and_verification_roundtrip() -> None:
    raw = "LumoStrongPass!2026"
    hashed = hash_password(raw)
    assert hashed != raw
    assert verify_password(raw, hashed) is True
    assert verify_password("WrongPassword!2026", hashed) is False


async def test_root_health_and_security_headers(client: httpx.AsyncClient) -> None:
    resp = await client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "online"
    assert "X-Correlation-ID" in resp.headers
    assert "X-Process-Time-Ms" in resp.headers


async def test_auth_routes_registered_in_openapi(client: httpx.AsyncClient) -> None:
    schema = await client.get("/api/openapi.json")
    assert schema.status_code == 200
    paths = list(schema.json().get("paths", {}).keys())
    assert any("auth" in p for p in paths), "Expected auth routes in OpenAPI schema"
    assert any(p.startswith("/api/v1/research") for p in paths), "Expected Feature #1 research routes"


async def test_login_rejects_malformed_payload(client: httpx.AsyncClient) -> None:
    schema = (await client.get("/api/openapi.json")).json().get("paths", {})
    login_paths = [p for p, m in schema.items() if p.endswith("/login") and "post" in m]
    assert login_paths, "Expected a POST */login endpoint"

    resp = await client.post(login_paths[0], json={})
    assert resp.status_code in (400, 401, 422)
