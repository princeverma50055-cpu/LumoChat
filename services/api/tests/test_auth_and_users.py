"""
LUMO Platform — Complete Phase 2 Authentication, CSRF & Tenant Isolation Tests
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma
"""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.security.passwords import hash_password, verify_password


def test_argon2id_password_hashing_never_stores_plaintext() -> None:
    raw = "LumoStrongPass#2026"
    hashed = hash_password(raw)
    assert raw not in hashed
    assert hashed.startswith("$argon2id$")
    assert verify_password(raw, hashed) is True
    assert verify_password("WrongPassword#2026", hashed) is False


@pytest.mark.asyncio
async def test_register_verify_email_and_fetch_me(client: AsyncClient) -> None:
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "prince@projectxhub.in",
            "password": "LumoFounder#2026",
            "display_name": "Prince Verma",
            "organization": "ProjectX Hub",
        },
    )
    assert reg_res.status_code == 201, reg_res.text
    body = reg_res.json()
    assert body["user"]["email"] == "prince@projectxhub.in"
    assert body["user"]["email_verified"] is False
    assert body["email_delivery_status"] == "SMTP_NOT_CONFIGURED"
    verify_token = body["verification_token_dev_only"]
    assert verify_token is not None

    # Verify email using issued token
    ver_res = await client.post(
        "/api/v1/auth/verify-email",
        json={"token": verify_token},
    )
    assert ver_res.status_code == 200
    assert ver_res.json()["email_verified"] is True
    assert ver_res.json()["status"] == "ACTIVE"

    # Fetch /api/v1/auth/me using session cookie
    me_res = await client.get("/api/v1/auth/me")
    assert me_res.status_code == 200
    assert me_res.json()["user"]["profile"]["display_name"] == "Prince Verma"


@pytest.mark.asyncio
async def test_csrf_protection_enforced_on_mutations(client: AsyncClient) -> None:
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "csrf_user@projectxhub.in",
            "password": "CsrfStrongPassword#2026",
            "display_name": "CSRF Tester",
        },
    )
    assert reg_res.status_code == 201
    csrf_token = reg_res.json()["csrf_token"]

    # Attempt PATCH without X-CSRF-Token header -> Must fail with 403
    no_csrf_res = await client.patch(
        "/api/v1/users/me/profile",
        json={"display_name": "Unauthorized Mutation"},
    )
    assert no_csrf_res.status_code == 403

    # Attempt PATCH with valid X-CSRF-Token header -> Must succeed with 200
    with_csrf_res = await client.patch(
        "/api/v1/users/me/profile",
        headers={"X-CSRF-Token": csrf_token},
        json={"display_name": "Authorized Name", "bio": "Security Engineer"},
    )
    assert with_csrf_res.status_code == 200
    assert with_csrf_res.json()["profile"]["display_name"] == "Authorized Name"


@pytest.mark.asyncio
async def test_cross_user_session_isolation(client: AsyncClient) -> None:
    """Verify User B cannot revoke User A's session."""
    # Register User A
    res_a = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "user_a@projectxhub.in",
            "password": "UserAPassword#2026",
            "display_name": "User A",
        },
    )
    assert res_a.status_code == 201
    sessions_a = await client.get("/api/v1/users/me/sessions")
    user_a_session_id = sessions_a.json()[0]["id"]

    # Register User B (overwrites active cookie on client to User B)
    res_b = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "user_b@projectxhub.in",
            "password": "UserBPassword#2026",
            "display_name": "User B",
        },
    )
    assert res_b.status_code == 201
    csrf_b = res_b.json()["csrf_token"]

    # User B tries to delete User A's session -> 404 Not Found
    attack_res = await client.delete(
        f"/api/v1/users/me/sessions/{user_a_session_id}",
        headers={"X-CSRF-Token": csrf_b},
    )
    assert attack_res.status_code == 404


@pytest.mark.asyncio
async def test_password_reset_revokes_existing_sessions(client: AsyncClient) -> None:
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "reset_test@projectxhub.in",
            "password": "InitialPass#2026",
            "display_name": "Reset User",
        },
    )
    assert reg_res.status_code == 201

    req_reset = await client.post(
        "/api/v1/auth/password-reset/request",
        json={"email": "reset_test@projectxhub.in"},
    )
    assert req_reset.status_code == 200
    reset_token = req_reset.json()["reset_token_dev_only"]
    assert reset_token is not None

    confirm_res = await client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"token": reset_token, "new_password": "UpdatedPass#2026"},
    )
    assert confirm_res.status_code == 200

    # Previous session must now be revoked (401)
    me_after_reset = await client.get("/api/v1/auth/me")
    assert me_after_reset.status_code == 401

    # Login with new password succeeds
    login_res = await client.post(
        "/api/v1/auth/login",
        json={
            "email": "reset_test@projectxhub.in",
            "password": "UpdatedPass#2026",
        },
    )
    assert login_res.status_code == 200


@pytest.mark.asyncio
async def test_user_data_export_and_account_deletion(client: AsyncClient) -> None:
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "export_del@projectxhub.in",
            "password": "DeleteMePass#2026",
            "display_name": "Export User",
        },
    )
    assert reg_res.status_code == 201
    csrf = reg_res.json()["csrf_token"]

    export_res = await client.get("/api/v1/users/me/export")
    assert export_res.status_code == 200
    export_json = export_res.json()
    assert export_json["platform"] == "LUMO"
    assert export_json["parent_organization"] == "ProjectX Hub"
    assert export_json["user"]["email"] == "export_del@projectxhub.in"

    del_res = await client.post(
        "/api/v1/users/me/delete",
        headers={"X-CSRF-Token": csrf},
        json={
            "password": "DeleteMePass#2026",
            "confirmation_phrase": "DELETE MY LUMO ACCOUNT",
        },
    )
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "ACCOUNT_DELETED"

    # Subsequent /me call must return 401
    after_del = await client.get("/api/v1/auth/me")
    assert after_del.status_code == 401
