from __future__ import annotations
from datetime import datetime, timezone
from typing import Any, Dict
import secrets, uuid
from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.api.dependencies.auth import create_access_token, get_current_user, hash_password, verify_password
from app.core.database import get_db
from app.models.core import User, UserRole
from app.schemas.auth import TokenResponse, UserLoginRequest, UserRegisterRequest, UserResponse

router = APIRouter(tags=["Authentication & RBAC"])
_EXTRA: Dict[str, Dict[str, Any]] = {}

def _user_dict(user: User) -> Dict[str, Any]:
    ex = _EXTRA.get(str(user.id), {})
    now = datetime.now(timezone.utc).isoformat()
    c_iso = user.created_at.isoformat() if getattr(user, "created_at", None) else now
    return {
        "id": str(user.id), "email": user.email, "role": "USER", "status": "ACTIVE",
        "email_verified": True, "email_verified_at": c_iso, "last_login_at": now, "created_at": c_iso,
        "profile": {"display_name": ex.get("display_name") or user.full_name or user.email.split("@")[0], "bio": "LUMO Member", "organization": ex.get("organization") or "ProjectX Hub", "timezone": "Asia/Kolkata", "avatar_url": None},
        "preferences": {"theme": "dark", "preferred_language": "en", "default_model_id": "lumo-7b-instruct", "memory_enabled": True, "search_citations_enabled": True, "reduced_motion": False},
    }

class V1Reg(BaseModel):
    email: str
    password: str
    display_name: str = "LUMO User"
    organization: str | None = None

class V1Log(BaseModel):
    email: str
    password: str
    device_label: str | None = "LUMO Web"

@router.post("/auth/register", response_model=UserResponse, status_code=201)
async def register_user(payload: UserRegisterRequest, db: AsyncSession = Depends(get_db)) -> User:
    ex = await db.execute(select(User).where(User.email == payload.email.lower()))
    if ex.scalar_one_or_none(): raise HTTPException(status_code=409, detail="Email already registered.")
    u = User(email=payload.email.lower(), hashed_password=hash_password(payload.password), full_name=payload.full_name, role=UserRole.USER, is_active=True)
    db.add(u); await db.commit(); await db.refresh(u)
    return u

@router.post("/auth/login", response_model=TokenResponse)
async def login_user(payload: UserLoginRequest, db: AsyncSession = Depends(get_db)) -> TokenResponse:
    r = await db.execute(select(User).where(User.email == payload.email.lower()))
    u = r.scalar_one_or_none()
    if not u or not verify_password(payload.password, u.hashed_password): raise HTTPException(status_code=401, detail="Invalid email or password.")
    t, exp = create_access_token(u.id, u.role)
    return TokenResponse(access_token=t, expires_in=exp, role=u.role.value, user=UserResponse.model_validate(u))

@router.get("/auth/me", response_model=UserResponse)
async def get_me(current_user: User = Depends(get_current_user)) -> User:
    return current_user

@router.post("/api/v1/auth/register", status_code=201)
async def v1_register(payload: V1Reg, response: Response, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    em = payload.email.strip().lower()
    ex = await db.execute(select(User).where(User.email == em))
    if ex.scalar_one_or_none(): raise HTTPException(status_code=409, detail="Email already exists.")
    u = User(email=em, hashed_password=hash_password(payload.password), full_name=payload.display_name.strip() or em.split("@")[0], role=UserRole.USER, is_active=True)
    db.add(u); await db.commit(); await db.refresh(u)
    _EXTRA[str(u.id)] = {"display_name": payload.display_name.strip(), "organization": payload.organization or "ProjectX Hub"}
    t, exp = create_access_token(u.id, u.role)
    response.set_cookie(key="access_token", value=t, httponly=True, max_age=exp, samesite="lax")
    return {"user": _user_dict(u), "access_token": t, "csrf_token": secrets.token_urlsafe(16), "email_delivery_status": "verified_active", "verification_token_dev_only": None}

@router.post("/api/v1/auth/login")
async def v1_login(payload: V1Log, response: Response, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    em = payload.email.strip().lower()
    r = await db.execute(select(User).where(User.email == em))
    u = r.scalar_one_or_none()
    if not u or not verify_password(payload.password, u.hashed_password): raise HTTPException(status_code=401, detail="Invalid email or password.")
    t, exp = create_access_token(u.id, u.role)
    response.set_cookie(key="access_token", value=t, httponly=True, max_age=exp, samesite="lax")
    return {"user": _user_dict(u), "access_token": t, "csrf_token": secrets.token_urlsafe(16), "email_delivery_status": "verified_active"}

@router.post("/api/v1/auth/logout")
async def v1_logout(response: Response) -> Dict[str, str]:
    response.delete_cookie("access_token")
    return {"status": "logged_out"}

@router.get("/api/v1/auth/me")
async def v1_me(current_user: User = Depends(get_current_user)) -> Dict[str, Any]:
    return {"user": _user_dict(current_user), "csrf_token": secrets.token_urlsafe(16), "email_delivery_status": "verified_active"}
