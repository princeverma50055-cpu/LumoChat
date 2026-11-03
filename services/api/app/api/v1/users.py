"""
LUMO Platform — User Profile, Preferences, Sessions, Data Export & Deletion Router
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma

Enforces strict per-user tenant isolation on every endpoint.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import List, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import get_db_session
from app.models.user import User, UserSession
from app.repositories.user_repository import UserRepository
from app.schemas.auth import (
    AccountDeleteRequest,
    SessionRecordResponse,
    UpdatePreferenceRequest,
    UpdateProfileRequest,
    UserDataExportResponse,
    UserResponse,
)
from app.security.dependencies import get_current_session_and_user
from app.services.auth_service import AuthService

router = APIRouter(prefix="/users", tags=["Users & Profile"])
settings = get_settings()


@router.patch("/me/profile", response_model=UserResponse)
async def update_my_profile(
    payload: UpdateProfileRequest,
    session_and_user: Tuple[UserSession, User] = Depends(
        get_current_session_and_user
    ),
    db: AsyncSession = Depends(get_db_session),
) -> UserResponse:
    _, user = session_and_user
    service = AuthService(db)
    updated_user = await service.update_profile(user=user, payload=payload)
    return UserResponse.model_validate(updated_user)


@router.patch("/me/preferences", response_model=UserResponse)
async def update_my_preferences(
    payload: UpdatePreferenceRequest,
    session_and_user: Tuple[UserSession, User] = Depends(
        get_current_session_and_user
    ),
    db: AsyncSession = Depends(get_db_session),
) -> UserResponse:
    _, user = session_and_user
    service = AuthService(db)
    updated_user = await service.update_preferences(user=user, payload=payload)
    return UserResponse.model_validate(updated_user)


@router.get("/me/sessions", response_model=List[SessionRecordResponse])
async def list_my_sessions(
    session_and_user: Tuple[UserSession, User] = Depends(
        get_current_session_and_user
    ),
    db: AsyncSession = Depends(get_db_session),
) -> List[SessionRecordResponse]:
    current_session, user = session_and_user
    repo = UserRepository(db)
    sessions = await repo.list_active_sessions_for_user(user.id)
    return [
        SessionRecordResponse(
            id=s.id,
            device_label=s.device_label,
            ip_address=s.ip_address,
            user_agent=s.user_agent,
            created_at=s.created_at,
            last_active_at=s.last_active_at,
            expires_at=s.expires_at,
            is_current=(s.id == current_session.id),
        )
        for s in sessions
    ]


@router.delete("/me/sessions/{session_id}")
async def revoke_my_session(
    session_id: uuid.UUID,
    session_and_user: Tuple[UserSession, User] = Depends(
        get_current_session_and_user
    ),
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    _, user = session_and_user
    repo = UserRepository(db)
    revoked = await repo.revoke_session_by_id(
        user_id=user.id, session_id=session_id
    )
    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found or does not belong to your account.",
        )
    await repo.record_audit_log(
        user_id=user.id,
        action="SESSION_REVOKED",
        resource_type="session",
        resource_id=str(session_id),
    )
    await db.commit()
    return {"status": "SESSION_REVOKED", "session_id": str(session_id)}


@router.get("/me/export", response_model=UserDataExportResponse)
async def export_my_data(
    session_and_user: Tuple[UserSession, User] = Depends(
        get_current_session_and_user
    ),
    db: AsyncSession = Depends(get_db_session),
) -> UserDataExportResponse:
    current_session, user = session_and_user
    repo = UserRepository(db)
    sessions = await repo.list_active_sessions_for_user(user.id)
    audits = await repo.list_audit_logs_for_user(user.id, limit=200)

    await repo.record_audit_log(
        user_id=user.id,
        action="USER_DATA_EXPORTED",
        resource_type="user",
        resource_id=str(user.id),
    )
    await db.commit()

    return UserDataExportResponse(
        exported_at=datetime.now(timezone.utc),
        platform=settings.LUMO_PRODUCT_NAME,
        parent_organization=settings.LUMO_PARENT_ORG,
        user=UserResponse.model_validate(user),
        active_sessions=[
            SessionRecordResponse(
                id=s.id,
                device_label=s.device_label,
                ip_address=s.ip_address,
                user_agent=s.user_agent,
                created_at=s.created_at,
                last_active_at=s.last_active_at,
                expires_at=s.expires_at,
                is_current=(s.id == current_session.id),
            )
            for s in sessions
        ],
        audit_events=[
            {
                "id": str(a.id),
                "action": a.action,
                "resource_type": a.resource_type,
                "created_at": a.created_at.isoformat(),
                "ip_address": a.ip_address,
            }
            for a in audits
        ],
    )


@router.post("/me/delete", status_code=status.HTTP_200_OK)
async def delete_my_account(
    payload: AccountDeleteRequest,
    request: Request,
    response: Response,
    session_and_user: Tuple[UserSession, User] = Depends(
        get_current_session_and_user
    ),
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    _, user = session_and_user
    service = AuthService(db)
    await service.delete_account(
        user=user,
        password=payload.password,
        ip_address=request.client.host if request.client else None,
    )
    response.delete_cookie(key=settings.SESSION_COOKIE_NAME, path="/")
    return {"status": "ACCOUNT_DELETED"}
