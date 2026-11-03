from typing import List
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies.auth import get_current_user
from app.core.security.rate_limiter import api_key_rate_limiter
from app.db.session import get_db_session
from app.models.core import User
from app.repositories.api_key_repo import APIKeyRepository, generate_raw_api_key
from app.schemas.dev_api import (
    APIKeyCreateRequest,
    APIKeyCreatedResponse,
    APIKeyOut,
)

router = APIRouter(prefix="/api/v1/developer", tags=["LUMO Developer Portal"])

@router.post(
    "/keys",
    response_model=APIKeyCreatedResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_developer_api_key(
    payload: APIKeyCreateRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> APIKeyCreatedResponse:
    raw_secret, key_prefix, key_hash = generate_raw_api_key()
    repo = APIKeyRepository(session, current_user.tenant_id)

    db_key = await repo.create(
        user_id=current_user.id,
        name=payload.name.strip(),
        key_prefix=key_prefix,
        key_hash=key_hash,
        rate_limit_rpm=payload.rate_limit_rpm,
    )
    await session.commit()
    await session.refresh(db_key)

    return APIKeyCreatedResponse(
        id=db_key.id,
        name=db_key.name,
        key_prefix=db_key.key_prefix,
        raw_secret_key=raw_secret,
        rate_limit_rpm=db_key.rate_limit_rpm,
        created_at=db_key.created_at,
    )

@router.get("/keys", response_model=List[APIKeyOut])
async def list_developer_api_keys(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[APIKeyOut]:
    repo = APIKeyRepository(session, current_user.tenant_id)
    keys = await repo.list_for_user(current_user.id)
    return [APIKeyOut.model_validate(k) for k in keys]

@router.delete("/keys/{key_id}", response_model=APIKeyOut)
async def revoke_developer_api_key(
    key_id: UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> APIKeyOut:
    repo = APIKeyRepository(session, current_user.tenant_id)
    revoked = await repo.revoke_key(key_id=key_id, user_id=current_user.id)
    if revoked is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found in your developer account.",
        )

    await session.commit()
    await session.refresh(revoked)
    api_key_rate_limiter.reset_key(str(revoked.id))
    return APIKeyOut.model_validate(revoked)
