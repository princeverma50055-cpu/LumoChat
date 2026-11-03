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
from app.models import User
from app.repositories.entities import TenantSystemRepository, UserRepository
from app.schemas.auth import (
    AuthenticatedUserContext,
    LoginRequest,
    RefreshTokenRequest,
    TokenResponse,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])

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

    if user is None or not verify_password(payload.password, getattr(user, "hashed_password", "")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid tenant or credentials",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Inactive user account",
        )

    access_token = create_token(
        user_id=user.id,
        tenant_id=tenant.id,
        role=user.role,
        token_type="access",
    )
    refresh_token = create_token(
        user_id=user.id,
        tenant_id=tenant.id,
        role=user.role,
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

    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User no longer active or found in tenant",
        )

    return TokenResponse(
        access_token=create_token(user.id, tenant_id, user.role, token_type="access"),
        refresh_token=create_token(user.id, tenant_id, user.role, token_type="refresh"),
        expires_in=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )

@router.get("/me", response_model=AuthenticatedUserContext, status_code=status.HTTP_200_OK)
async def get_me(current_user: User = Depends(get_current_user)) -> AuthenticatedUserContext:
    return AuthenticatedUserContext.model_validate(current_user)

@router.get("/admin-only", status_code=status.HTTP_200_OK)
async def admin_check(
    current_user: User = Depends(require_roles("admin", "owner")),
) -> dict:
    return {
        "status": "authorized",
        "user_id": str(current_user.id),
        "tenant_id": str(current_user.tenant_id),
        "role": current_user.role,
    }
