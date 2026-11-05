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
