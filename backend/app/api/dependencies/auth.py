from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from typing import Callable, Optional, Tuple
from uuid import UUID

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security.jwt import decode_and_verify_token
from app.db.session import get_db_session
from app.models.core import AccountStatus, DEFAULT_TENANT_UUID, User, UserSession
from app.security.csrf import verify_csrf_token

bearer_scheme = HTTPBearer(auto_error=False)
SAFE_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})
SESSION_COOKIE_NAME = os.getenv("SESSION_COOKIE_NAME", "lumo_session")
CSRF_SECRET_KEY = os.getenv("CSRF_SECRET_KEY", "").strip() or os.urandom(32).hex()


async def get_current_user_and_session(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    session: AsyncSession = Depends(get_db_session),
) -> Tuple[User, Optional[UserSession]]:
    """
    Unified fail-closed authentication dependency:
    1. Authorization: Bearer <jwt> (stateless, CSRF-exempt).
    2. HttpOnly session cookie (`lumo_session`): requires valid X-CSRF-Token header
       on all state-mutating HTTP methods (POST/PUT/PATCH/DELETE).
    """
    # 1. Bearer JWT path
    if credentials is not None and credentials.scheme.lower() == "bearer":
        try:
            payload = decode_and_verify_token(credentials.credentials, expected_type="access")
            user_id = UUID(payload["sub"])
            tenant_id = UUID(payload.get("tid", str(DEFAULT_TENANT_UUID)))
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication failed.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        user = (await session.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication failed.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not user.is_active or user.status in (AccountStatus.SUSPENDED, AccountStatus.DELETED):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Account is inactive or suspended.",
            )
        if not user.tenant_id:
            user.tenant_id = tenant_id
        return user, None

    # 2. HttpOnly session cookie path (fail-closed CSRF on unsafe methods)
    raw_cookie = request.cookies.get(SESSION_COOKIE_NAME)
    if raw_cookie:
        token_hash = hashlib.sha256(raw_cookie.encode("utf-8")).hexdigest()
        now = datetime.now(timezone.utc)

        stmt = select(UserSession).where(
            UserSession.token_hash == token_hash,
            UserSession.revoked_at.is_(None),
            UserSession.expires_at > now,
        )
        user_sess = (await session.execute(stmt)).scalar_one_or_none()
        if user_sess is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session is invalid or expired.",
            )

        # P0-2 FIX: Mandatory CSRF check on unsafe methods — missing header fails closed
        if request.method.upper() not in SAFE_HTTP_METHODS:
            csrf_header = request.headers.get("X-CSRF-Token")
            if not csrf_header or not verify_csrf_token(csrf_header, user_sess.csrf_secret):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="CSRF token missing or invalid.",
                )

        user = (
            await session.execute(select(User).where(User.id == user_sess.user_id))
        ).scalar_one_or_none()
        if user is None or not user.is_active or user.status in (
            AccountStatus.SUSPENDED,
            AccountStatus.DELETED,
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Account is inactive or suspended.",
            )

        user_sess.last_active_at = now
        return user, user_sess

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required.",
    )


async def get_current_user(
    pair: Tuple[User, Optional[UserSession]] = Depends(get_current_user_and_session),
) -> User:
    return pair[0]


def require_roles(*allowed_roles: str) -> Callable:
    """Enforces Role-Based Access Control (case-insensitive role comparison)."""
    normalized_allowed = {r.lower() for r in allowed_roles}

    async def role_checker(current_user: User = Depends(get_current_user)) -> User:
        raw_role = getattr(current_user, "role", "user")
        role_str = str(getattr(raw_role, "value", raw_role)).lower()
        if role_str not in normalized_allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions.",
            )
        return current_user

    return role_checker
