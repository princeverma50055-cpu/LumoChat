"""
LUMO Platform — Authentication, CSRF & Role-Based Access Control Dependencies
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Tuple

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import get_db_session
from app.models.user import AccountStatus, User, UserRole, UserSession
from app.repositories.user_repository import UserRepository
from app.security.tokens import hash_token_sha256, verify_csrf_token

settings = get_settings()

SAFE_HTTP_METHODS = {"GET", "HEAD", "OPTIONS", "TRACE"}


async def get_current_session_and_user(
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> Tuple[UserSession, User]:
    """
    Validate the HTTP-only session cookie, enforce expiration and revocation rules,
    verify CSRF on state-changing HTTP methods, and return (UserSession, User).
    """
    raw_cookie = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if not raw_cookie:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. No active LUMO session cookie present.",
        )

    token_hash = hash_token_sha256(raw_cookie)
    repo = UserRepository(db)
    session_record = await repo.get_active_session_by_hash(token_hash)

    if not session_record:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session is invalid, expired, or has been revoked.",
        )

    user = await repo.get_user_by_id(session_record.user_id)
    if not user or user.status in (AccountStatus.SUSPENDED, AccountStatus.DELETED):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is suspended or deleted.",
        )

    # Enforce CSRF validation on all state-mutating requests (POST, PUT, PATCH, DELETE)
    if request.method.upper() not in SAFE_HTTP_METHODS:
        csrf_header = request.headers.get("X-CSRF-Token")
        if not verify_csrf_token(csrf_header, session_record.csrf_secret):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="CSRF token validation failed. Provide a valid X-CSRF-Token header.",
            )

    # Update last_active_at timestamp
    session_record.last_active_at = datetime.now(timezone.utc)
    await db.commit()

    return session_record, user


async def get_current_user(
    session_and_user: Tuple[UserSession, User] = Depends(get_current_session_and_user),
) -> User:
    return session_and_user[1]


def require_roles(*allowed_roles: UserRole) -> Callable:
    """Dependency factory enforcing Role-Based Access Control (RBAC)."""

    async def _role_checker(user: User = Depends(get_current_user)) -> User:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions. Required role: {[r.value for r in allowed_roles]}",
            )
        return user

    return _role_checker
