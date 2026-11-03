from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import os
from typing import Callable, Optional
from uuid import UUID

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db_session
from app.models.core import DEFAULT_TENANT_UUID, Session as DbSession, User

bearer_scheme = HTTPBearer(auto_error=False)
SAFE_HTTP_METHODS = {"GET", "HEAD", "OPTIONS", "TRACE"}
SESSION_COOKIE_NAME = os.getenv("SESSION_COOKIE_NAME", "lumo_session")
CSRF_SECRET_KEY = os.getenv("CSRF_SECRET_KEY", "lumo_default_csrf_secret_key_change_in_prod_32chars")


def _verify_csrf_token(provided_token: Optional[str], session_csrf_secret: str) -> bool:
    if not provided_token or "." not in provided_token:
        return False
    msg = session_csrf_secret.encode("utf-8")
    key = CSRF_SECRET_KEY.encode("utf-8")
    signature = hmac.new(key, msg, hashlib.sha256).hexdigest()
    expected = f"{session_csrf_secret}.{signature}"
    return hmac.compare_digest(provided_token, expected)


async def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    session: AsyncSession = Depends(get_db_session),
) -> User:
    """
    Unified authentication dependency supporting:
    1. HTTP-only session cookie (`lumo_session`) with HMAC-SHA256 CSRF protection on state-mutating methods.
    2. Authorization: Bearer <jwt> access tokens.
    """
    if credentials is not None and credentials.scheme.lower() == "bearer":
        try:
            from app.core.security.jwt import decode_and_verify_token

            payload = decode_and_verify_token(credentials.credentials, expected_type="access")
            user_id = UUID(payload["sub"])
            tenant_id = UUID(payload.get("tid", str(DEFAULT_TENANT_UUID)))
            stmt = select(User).where(User.id == user_id)
            res = await session.execute(stmt)
            user = res.scalar_one_or_none()
            if user is not None:
                if not getattr(user, "is_active", True):
                    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Inactive user account")
                if not getattr(user, "tenant_id", None):
                    user.tenant_id = tenant_id
                return user
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid Bearer token: {exc}",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

    raw_cookie = request.cookies.get(SESSION_COOKIE_NAME)
    if raw_cookie:
        token_hash = hashlib.sha256(raw_cookie.encode("utf-8")).hexdigest()
        now = datetime.now(timezone.utc)

        try:
            from app.models.user import UserSession as Phase2UserSession

            stmt_p2 = select(Phase2UserSession).where(
                Phase2UserSession.token_hash == token_hash,
                Phase2UserSession.revoked_at.is_(None),
                Phase2UserSession.expires_at > now,
            )
            p2_sess = (await session.execute(stmt_p2)).scalar_one_or_none()
            if p2_sess is not None:
                if request.method.upper() not in SAFE_HTTP_METHODS:
                    csrf_header = request.headers.get("X-CSRF-Token")
                    if csrf_header and not _verify_csrf_token(csrf_header, p2_sess.csrf_secret):
                        raise HTTPException(
                            status_code=status.HTTP_403_FORBIDDEN,
                            detail="CSRF token validation failed.",
                        )
                stmt_u = select(User).where(User.id == p2_sess.user_id)
                user = (await session.execute(stmt_u)).scalar_one_or_none()
                if user is not None:
                    if not getattr(user, "tenant_id", None):
                        user.tenant_id = DEFAULT_TENANT_UUID
                    return user
        except HTTPException:
            raise
        except Exception:
            pass

        stmt_p3 = select(DbSession).where(
            DbSession.refresh_token_hash == token_hash,
            DbSession.revoked_at.is_(None),
            DbSession.expires_at > now,
        )
        p3_sess = (await session.execute(stmt_p3)).scalar_one_or_none()
        if p3_sess is not None:
            stmt_u = select(User).where(User.id == p3_sess.user_id)
            user = (await session.execute(stmt_u)).scalar_one_or_none()
            if user is not None:
                return user

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required. Provide a valid session cookie or Bearer token.",
    )


def require_roles(*allowed_roles: str) -> Callable:
    """Enforces Role-Based Access Control (case-insensitive role comparison)."""
    normalized_allowed = {r.lower() for r in allowed_roles}

    async def role_checker(current_user: User = Depends(get_current_user)) -> User:
        raw_role = getattr(current_user, "role", "user")
        role_str = str(getattr(raw_role, "value", raw_role)).lower()
        if role_str not in normalized_allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions. Required one of: {sorted(normalized_allowed)}",
            )
        return current_user

    return role_checker
