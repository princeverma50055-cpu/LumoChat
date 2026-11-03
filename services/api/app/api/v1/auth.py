"""
LUMO Platform — Authentication Endpoints (/api/v1/auth/*)
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma
"""

from __future__ import annotations

import os
from typing import Literal, Tuple

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import get_db_session
from app.middleware.rate_limit import auth_rate_limiter
from app.models.user import User, UserSession
from app.repositories.user_repository import UserRepository
from app.schemas.auth import (
    AuthSessionResult,
    ChangePasswordRequest,
    LoginRequest,
    PasswordResetConfirmRequest,
    PasswordResetRequest,
    RegisterRequest,
    UserResponse,
    VerifyEmailRequest,
)
from app.security.dependencies import get_current_session_and_user
from app.security.tokens import generate_csrf_token
from app.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["Authentication"])
settings = get_settings()

SameSitePolicy = Literal["lax", "strict", "none"]


def _resolve_cookie_security(request: Request | None = None) -> Tuple[bool, SameSitePolicy]:
    """
    Determines `secure` and `samesite` cookie attributes dynamically.
    When deployed across Vercel (frontend) + Render (backend) over HTTPS,
    enforces `SameSite=None; Secure` so cross-origin session cookies persist.
    """
    env_mode = os.getenv("ENVIRONMENT", getattr(settings, "ENVIRONMENT", "development")).lower()
    is_render = os.getenv("RENDER", "").lower() == "true"
    forwarded_proto = (request.headers.get("x-forwarded-proto", "") if request else "").lower()
    origin = (request.headers.get("origin", "") if request else "").lower()

    is_cross_origin_https = (
        env_mode == "production"
        or is_render
        or forwarded_proto == "https"
        or origin.startswith("https://")
    )

    explicit_secure = os.getenv("COOKIE_SECURE", os.getenv("SESSION_COOKIE_SECURE", "")).lower()
    if explicit_secure in ("true", "1", "yes"):
        secure = True
    elif explicit_secure in ("false", "0", "no"):
        secure = False
    else:
        secure = True if is_cross_origin_https else bool(settings.SESSION_COOKIE_SECURE)

    explicit_samesite = os.getenv(
        "COOKIE_SAMESITE", os.getenv("SESSION_COOKIE_SAMESITE", "")
    ).lower()
    if explicit_samesite in ("lax", "strict", "none"):
        samesite: SameSitePolicy = explicit_samesite  # type: ignore[assignment]
    elif is_cross_origin_https:
        samesite = "none"
    else:
        default_ss = str(getattr(settings, "SESSION_COOKIE_SAMESITE", "lax")).lower()
        samesite = default_ss if default_ss in ("lax", "strict", "none") else "lax"  # type: ignore[assignment]

    # Browser specification: SameSite="none" MUST have Secure=True
    if samesite == "none":
        secure = True

    return secure, samesite


def _set_session_cookie(
    response: Response, raw_session_token: str, request: Request | None = None
) -> None:
    secure, samesite = _resolve_cookie_security(request)
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=raw_session_token,
        max_age=settings.SESSION_TTL_SECONDS,
        httponly=settings.SESSION_COOKIE_HTTPONLY,
        secure=secure,
        samesite=samesite,
        path="/",
    )


def _clear_session_cookie(
    response: Response, request: Request | None = None
) -> None:
    secure, samesite = _resolve_cookie_security(request)
    response.delete_cookie(
        key=settings.SESSION_COOKIE_NAME,
        path="/",
        secure=secure,
        httponly=settings.SESSION_COOKIE_HTTPONLY,
        samesite=samesite,
    )


@router.post(
    "/register",
    response_model=AuthSessionResult,
    status_code=status.HTTP_201_CREATED,
)
async def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db_session),
) -> AuthSessionResult:
    auth_rate_limiter.check(request, key_suffix="register")
    service = AuthService(db)
    user, raw_session, csrf_token, email_status, dev_verify_token = (
        await service.register_user(
            payload=payload,
            ip_address=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
        )
    )
    _set_session_cookie(response, raw_session, request=request)
    return AuthSessionResult(
        user=UserResponse.model_validate(user),
        csrf_token=csrf_token,
        email_delivery_status=email_status,
        verification_token_dev_only=dev_verify_token,
    )


@router.post("/login", response_model=AuthSessionResult)
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db_session),
) -> AuthSessionResult:
    auth_rate_limiter.check(request, key_suffix="login")
    service = AuthService(db)
    user, raw_session, csrf_token = await service.login_user(
        payload=payload,
        ip_address=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
    )
    _set_session_cookie(response, raw_session, request=request)
    return AuthSessionResult(
        user=UserResponse.model_validate(user),
        csrf_token=csrf_token,
        email_delivery_status="NOT_APPLICABLE",
        verification_token_dev_only=None,
    )


@router.post("/logout", status_code=status.HTTP_200_OK)
async def logout(
    request: Request,
    response: Response,
    session_and_user: Tuple[UserSession, User] = Depends(
        get_current_session_and_user
    ),
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    current_session, user = session_and_user
    repo = UserRepository(db)
    await repo.revoke_session_by_id(user.id, current_session.id)
    await repo.record_audit_log(
        user_id=user.id,
        action="USER_LOGOUT",
        resource_type="session",
        resource_id=str(current_session.id),
        ip_address=request.client.host if request.client else None,
    )
    await db.commit()
    _clear_session_cookie(response, request=request)
    return {"status": "LOGGED_OUT"}


@router.get("/me", response_model=AuthSessionResult)
async def get_current_authenticated_user(
    session_and_user: Tuple[UserSession, User] = Depends(
        get_current_session_and_user
    ),
) -> AuthSessionResult:
    current_session, user = session_and_user
    csrf_token = generate_csrf_token(current_session.csrf_secret)
    return AuthSessionResult(
        user=UserResponse.model_validate(user),
        csrf_token=csrf_token,
        email_delivery_status="NOT_APPLICABLE",
        verification_token_dev_only=None,
    )


@router.post("/verify-email", response_model=UserResponse)
async def verify_email(
    payload: VerifyEmailRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> UserResponse:
    auth_rate_limiter.check(request, key_suffix="verify_email")
    service = AuthService(db)
    user = await service.verify_email_token(
        raw_token=payload.token,
        ip_address=request.client.host if request.client else None,
    )
    return UserResponse.model_validate(user)


@router.post("/password-reset/request")
async def request_password_reset(
    payload: PasswordResetRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    auth_rate_limiter.check(request, key_suffix="pwd_reset_req")
    service = AuthService(db)
    delivery_status, dev_reset_token = await service.request_password_reset(
        email=payload.email,
        ip_address=request.client.host if request.client else None,
    )
    return {
        "status": "PASSWORD_RESET_PROCESSED",
        "email_delivery_status": delivery_status,
        "reset_token_dev_only": dev_reset_token,
    }


@router.post("/password-reset/confirm")
async def confirm_password_reset(
    payload: PasswordResetConfirmRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    auth_rate_limiter.check(request, key_suffix="pwd_reset_confirm")
    service = AuthService(db)
    await service.confirm_password_reset(
        payload=payload,
        ip_address=request.client.host if request.client else None,
    )
    return {"status": "PASSWORD_UPDATED"}


@router.post("/password/change")
async def change_password(
    payload: ChangePasswordRequest,
    request: Request,
    session_and_user: Tuple[UserSession, User] = Depends(
        get_current_session_and_user
    ),
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    current_session, user = session_and_user
    service = AuthService(db)
    await service.change_password(
        user=user,
        current_session=current_session,
        payload=payload,
        ip_address=request.client.host if request.client else None,
    )
    return {"status": "PASSWORD_CHANGED"}
