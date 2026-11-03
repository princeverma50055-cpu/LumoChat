from datetime import datetime, timezone
from typing import Optional, Sequence
from uuid import UUID
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ai_agents import AIModel, ModelProvider
from app.models.core import AuditLog, Session as UserSession, User
from app.repositories.base import TenantRepository

class AdminUserRepository(TenantRepository[User]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(User, session, tenant_id)

    async def list_tenant_users(
        self,
        role_filter: Optional[str] = None,
        is_active_filter: Optional[bool] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[User]:
        stmt = select(User).where(User.tenant_id == self.tenant_id)
        if role_filter is not None:
            stmt = stmt.where(User.role == role_filter)
        if is_active_filter is not None:
            stmt = stmt.where(User.is_active.is_(is_active_filter))

        stmt = stmt.order_by(User.created_at.desc()).limit(limit).offset(offset)
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def revoke_all_user_sessions(self, user_id: UUID) -> int:
        stmt = (
            update(UserSession)
            .where(
                UserSession.tenant_id == self.tenant_id,
                UserSession.user_id == user_id,
                UserSession.revoked_at.is_(None),
            )
            .values(revoked_at=datetime.now(timezone.utc))
        )
        result = await self.session.execute(stmt)
        return int(result.rowcount or 0)

class AdminAuditLogRepository(TenantRepository[AuditLog]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(AuditLog, session, tenant_id)

    async def list_filtered_logs(
        self,
        action: Optional[str] = None,
        resource_type: Optional[str] = None,
        actor_user_id: Optional[UUID] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Sequence[AuditLog]:
        stmt = select(AuditLog).where(AuditLog.tenant_id == self.tenant_id)
        if action:
            stmt = stmt.where(AuditLog.action == action)
        if resource_type:
            stmt = stmt.where(AuditLog.resource_type == resource_type)
        if actor_user_id:
            stmt = stmt.where(AuditLog.user_id == actor_user_id)

        stmt = stmt.order_by(AuditLog.created_at.desc()).limit(limit).offset(offset)
        result = await self.session.execute(stmt)
        return result.scalars().all()

class AdminAIRuntimeRepository:
    """System-level repository managing self-hosted model providers and AI model configs."""
    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_providers(self) -> Sequence[ModelProvider]:
        stmt = select(ModelProvider).order_by(ModelProvider.created_at.asc())
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def get_provider_by_id(self, provider_id: UUID) -> Optional[ModelProvider]:
        stmt = select(ModelProvider).where(ModelProvider.id == provider_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_models(self) -> Sequence[AIModel]:
        stmt = select(AIModel).order_by(AIModel.is_default.desc(), AIModel.slug.asc())
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def get_model_by_slug(self, slug: str) -> Optional[AIModel]:
        stmt = select(AIModel).where(AIModel.slug == slug)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def clear_default_models(self) -> None:
        await self.session.execute(update(AIModel).values(is_default=False))
