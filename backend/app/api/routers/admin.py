from typing import List, Optional
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies.auth import get_current_user, require_roles
from app.db.session import get_db_session
from app.models.core import User
from app.repositories.admin_repo import (
    AdminAIRuntimeRepository,
    AdminAuditLogRepository,
    AdminUserRepository,
)
from app.schemas.admin import (
    AdminAIModelOut,
    AdminAIModelUpdateRequest,
    AdminAuditLogOut,
    AdminModelProviderOut,
    AdminModelProviderToggleRequest,
    AdminOperationsSummaryOut,
    AdminUserModerationRequest,
    AdminUserOut,
)
from app.services.admin_service import LumoAdminService

router = APIRouter(
    prefix="/api/v1/admin",
    tags=["LUMO Admin & Operations"],
    dependencies=[Depends(require_roles("admin", "owner"))],
)

@router.get("/telemetry", response_model=AdminOperationsSummaryOut)
async def get_operations_telemetry(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> AdminOperationsSummaryOut:
    service = LumoAdminService(session, current_user.tenant_id, current_user.id)
    return await service.get_operations_summary()

@router.get("/users", response_model=List[AdminUserOut])
async def list_tenant_users(
    role: Optional[str] = Query(default=None),
    is_active: Optional[bool] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[AdminUserOut]:
    repo = AdminUserRepository(session, current_user.tenant_id)
    users = await repo.list_tenant_users(
        role_filter=role, is_active_filter=is_active, limit=limit, offset=offset
    )
    return [AdminUserOut.model_validate(u) for u in users]

@router.patch("/users/{user_id}", response_model=AdminUserOut)
async def moderate_tenant_user(
    user_id: UUID,
    payload: AdminUserModerationRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> AdminUserOut:
    service = LumoAdminService(session, current_user.tenant_id, current_user.id)
    client_ip = request.client.host if request.client else None
    try:
        return await service.moderate_user(user_id, payload, ip_address=client_ip)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

@router.get("/audit-logs", response_model=List[AdminAuditLogOut])
async def list_audit_logs(
    action: Optional[str] = Query(default=None),
    resource_type: Optional[str] = Query(default=None),
    actor_user_id: Optional[UUID] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[AdminAuditLogOut]:
    repo = AdminAuditLogRepository(session, current_user.tenant_id)
    logs = await repo.list_filtered_logs(
        action=action,
        resource_type=resource_type,
        actor_user_id=actor_user_id,
        limit=limit,
        offset=offset,
    )
    return [AdminAuditLogOut.model_validate(log) for log in logs]

@router.get("/providers", response_model=List[AdminModelProviderOut])
async def list_ai_providers(
    session: AsyncSession = Depends(get_db_session),
) -> List[AdminModelProviderOut]:
    repo = AdminAIRuntimeRepository(session)
    providers = await repo.list_providers()
    return [AdminModelProviderOut.model_validate(p) for p in providers]

@router.patch("/providers/{provider_id}", response_model=AdminModelProviderOut)
async def toggle_ai_provider(
    provider_id: UUID,
    payload: AdminModelProviderToggleRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> AdminModelProviderOut:
    service = LumoAdminService(session, current_user.tenant_id, current_user.id)
    client_ip = request.client.host if request.client else None
    try:
        return await service.toggle_model_provider(provider_id, payload, ip_address=client_ip)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

@router.get("/models", response_model=List[AdminAIModelOut])
async def list_ai_models_admin(
    session: AsyncSession = Depends(get_db_session),
) -> List[AdminAIModelOut]:
    repo = AdminAIRuntimeRepository(session)
    models = await repo.list_models()
    return [AdminAIModelOut.model_validate(m) for m in models]

@router.patch("/models/{model_slug}", response_model=AdminAIModelOut)
async def update_ai_model_config(
    model_slug: str,
    payload: AdminAIModelUpdateRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> AdminAIModelOut:
    service = LumoAdminService(session, current_user.tenant_id, current_user.id)
    client_ip = request.client.host if request.client else None
    try:
        return await service.update_ai_model_runtime(model_slug, payload, ip_address=client_ip)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
