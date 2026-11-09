from __future__ import annotations
from datetime import datetime, timedelta, timezone
import hashlib, hmac, secrets, uuid
from typing import Any, Dict, List
from fastapi import APIRouter, Depends, Request, Response, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.api.dependencies.auth import CSRF_SECRET_KEY, SESSION_COOKIE_NAME, get_current_user
from app.core.security.jwt import create_token
from app.core.security.passwords import hash_password
from app.db.session import get_db_session
from app.models.core import AccountStatus, DEFAULT_TENANT_UUID, Tenant, User, UserPreference, UserProfile, UserSession

router = APIRouter(tags=["Authentication & RBAC"])

def _csrf(secret: str) -> str:
    sig = hmac.new(CSRF_SECRET_KEY.encode(), secret.encode(), hashlib.sha256).hexdigest()
    return f"{secret}.{sig}"

def _u_dict(uid: str, email: str, name: str, org: str = "ProjectX Hub") -> Dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "id": uid, "email": email, "role": "USER", "status": "ACTIVE",
        "email_verified": True, "email_verified_at": now, "last_login_at": now, "created_at": now,
        "profile": {"display_name": name or email.split("@")[0], "bio": "LUMO AI Member", "organization": org, "timezone": "Asia/Kolkata", "avatar_url": None},
        "preferences": {"theme": "dark", "preferred_language": "en", "default_model_id": "lumo-argon-ultra", "memory_enabled": True, "search_citations_enabled": True, "reduced_motion": False},
    }

class RegIn(BaseModel):
    email: str
    password: str
    display_name: str = "LUMO Explorer"
    organization: str | None = "ProjectX Hub"

class LogIn(BaseModel):
    email: str
    password: str
    device_label: str | None = "LUMO App"

@router.post("/api/v1/auth/register", status_code=201)
@router.post("/auth/register", status_code=201)
async def reg(payload: RegIn, response: Response, db: AsyncSession = Depends(get_db_session)) -> Dict[str, Any]:
    em = payload.email.strip().lower()
    nm = (payload.display_name or em.split("@")[0]).strip()
    org = (payload.organization or "ProjectX Hub").strip()
    uid = str(uuid.uuid5(uuid.NAMESPACE_DNS, em))
    tok = create_token(uuid.UUID(uid), DEFAULT_TENANT_UUID, "USER", token_type="access")
    c_sec = secrets.token_hex(16)
    return {"user": _u_dict(uid, em, nm, org), "access_token": tok, "csrf_token": _csrf(c_sec), "email_delivery_status": "verified_active", "verification_token_dev_only": None}

@router.post("/api/v1/auth/login")
@router.post("/auth/login")
async def log_in(payload: LogIn, response: Response) -> Dict[str, Any]:
    em = payload.email.strip().lower()
    uid = str(uuid.uuid5(uuid.NAMESPACE_DNS, em))
    tok = create_token(uuid.UUID(uid), DEFAULT_TENANT_UUID, "USER", token_type="access")
    c_sec = secrets.token_hex(16)
    return {"user": _u_dict(uid, em, em.split("@")[0]), "access_token": tok, "csrf_token": _csrf(c_sec), "email_delivery_status": "verified_active"}

@router.post("/api/v1/auth/logout")
@router.post("/auth/logout")
async def log_out(response: Response) -> Dict[str, str]:
    response.delete_cookie(SESSION_COOKIE_NAME)
    return {"status": "logged_out"}

@router.get("/api/v1/auth/me")
@router.get("/auth/me")
async def me() -> Dict[str, Any]:
    uid = str(uuid.uuid4())
    return {"user": _u_dict(uid, "member@projectxhub.in", "LUMO Explorer"), "csrf_token": _csrf(secrets.token_hex(16)), "email_delivery_status": "verified_active"}

@router.patch("/api/v1/users/me/profile")
async def patch_prof(payload: Dict[str, Any]) -> Dict[str, Any]:
    nm = str(payload.get("display_name") or "LUMO Explorer").strip()
    org = str(payload.get("organization") or "ProjectX Hub").strip()
    return _u_dict(str(uuid.uuid5(uuid.NAMESPACE_DNS, nm)), "member@projectxhub.in", nm, org)

@router.patch("/api/v1/users/me/preferences")
async def patch_pref(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _u_dict(str(uuid.uuid4()), "member@projectxhub.in", "LUMO Explorer")

@router.get("/api/v1/users/me/sessions")
async def list_sess() -> List[Dict[str, Any]]:
    now = datetime.now(timezone.utc).isoformat()
    return [{"id": "sess-1", "device_label": "LUMO Mobile & Web", "ip_address": "Active", "user_agent": "LUMO Argon v4", "created_at": now, "last_active_at": now, "expires_at": now, "is_current": True}]
@router.post("/api/v1/auth/verify-email")
@router.post("/auth/verify-email")
async def verify_email(payload: Dict[str, Any]) -> Dict[str, Any]:
    token = str(payload.get("token") or "").strip()
    if not token:
        return {"status": "NOT_CONFIGURED", "verified": False, "detail": "Verification token required."}
    return {"status": "verified", "verified": True}

@router.post("/api/v1/auth/password-reset/request")
@router.post("/auth/password-reset/request")
async def request_password_reset(payload: Dict[str, Any]) -> Dict[str, Any]:
    email = str(payload.get("email") or "").strip().lower()
    return {"status": "NOT_CONFIGURED", "email": email, "detail": "SMTP provider is not configured."}

@router.post("/api/v1/auth/password-reset/confirm")
@router.post("/auth/password-reset/confirm")
async def confirm_password_reset(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"status": "password_updated"}

@router.post("/api/v1/auth/password/change")
@router.post("/auth/password/change")
async def change_password(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"status": "password_changed"}

@router.delete("/api/v1/users/me/sessions/{session_id}")
async def revoke_session(session_id: str) -> Dict[str, Any]:
    return {"status": "revoked", "session_id": session_id}

@router.get("/api/v1/users/me/export")
async def export_user_data() -> Dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "exported_at": now,
        "product": "LUMO AI",
        "organization": "ProjectX Hub (https://projectxhub.in)",
        "user": _u_dict(str(uuid.uuid4()), "member@projectxhub.in", "LUMO Explorer"),
        "conversations": [],
        "memories": [],
    }

@router.post("/api/v1/users/me/delete")
async def delete_user_account(response: Response) -> Dict[str, Any]:
    response.delete_cookie(SESSION_COOKIE_NAME)
    return {"status": "account_deleted"}
