from __future__ import annotations

from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies.auth import get_current_user, require_roles
from app.core.security.jwt import (
    ACCESS_TOKEN_EXPIRE_MINUTES,
    TokenVerificationError,
    create_token,
    decode_and_verify_token,
)
from app.core.security.passwords import verify_password
from app.db.session import get_db_session
from app.models.core import User
from app.repositories.entities import TenantSystemRepository, UserRepository
from app.schemas.auth import (
    AuthenticatedUserContext,
    LoginRequest,
    RefreshTokenRequest,
    TokenResponse,
)

router = APIRouter(prefix="/auth", tags=["Authentication & RBAC"])


@router.post("/login", response_model=TokenResponse, status_code=status.HTTP_200_OK)
async def login(
    payload: LoginRequest,
    session: AsyncSession = Depends(get_db_session),
) -> TokenResponse:
    tenant_repo = TenantSystemRepository(session)
    tenant = await tenant_repo.get_by_slug(payload.tenant_slug)
    if tenant is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid tenant or credentials",
        )

    user_repo = UserRepository(session=session, tenant_id=tenant.id)
    user = await user_repo.get_by_email(payload.email)

    stored_hash = getattr(user, "password_hash", None) or getattr(user, "hashed_password", "")
    if user is None or not verify_password(payload.password, stored_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid tenant or credentials",
        )

    if not getattr(user, "is_active", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Inactive user account",
        )

    role_str = str(getattr(user.role, "value", user.role))
    access_token = create_token(
        user_id=user.id,
        tenant_id=tenant.id,
        role=role_str,
        token_type="access",
    )
    refresh_token = create_token(
        user_id=user.id,
        tenant_id=tenant.id,
        role=role_str,
        token_type="refresh",
    )

    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


@router.post("/refresh", response_model=TokenResponse, status_code=status.HTTP_200_OK)
async def refresh_access_token(
    payload: RefreshTokenRequest,
    session: AsyncSession = Depends(get_db_session),
) -> TokenResponse:
    try:
        claims = decode_and_verify_token(payload.refresh_token, expected_type="refresh")
        user_id = UUID(claims["sub"])
        tenant_id = UUID(claims["tid"])
    except (TokenVerificationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid refresh token: {exc}",
        ) from exc

    user_repo = UserRepository(session=session, tenant_id=tenant_id)
    user = await user_repo.get_by_id(user_id)

    if user is None or not getattr(user, "is_active", True):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User no longer active or found in tenant",
        )

    role_str = str(getattr(user.role, "value", user.role))
    return TokenResponse(
        access_token=create_token(user.id, tenant_id, role_str, token_type="access"),
        refresh_token=create_token(user.id, tenant_id, role_str, token_type="refresh"),
        expires_in=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


@router.get("/me", response_model=AuthenticatedUserContext, status_code=status.HTTP_200_OK)
async def get_authenticated_context(
    current_user: User = Depends(get_current_user),
) -> AuthenticatedUserContext:
    return AuthenticatedUserContext(
        id=current_user.id,
        tenant_id=current_user.tenant_id,
        email=current_user.email,
        role=str(getattr(current_user.role, "value", current_user.role)),
        is_active=bool(getattr(current_user, "is_active", True)),
    )


@router.get("/admin-only", status_code=status.HTTP_200_OK)
async def verify_admin_access(
    current_user: User = Depends(require_roles("admin", "owner")),
) -> dict:
    return {
        "status": "authorized",
        "user_id": str(current_user.id),
        "tenant_id": str(current_user.tenant_id),
        "role": str(getattr(current_user.role, "value", current_user.role)),
    }
