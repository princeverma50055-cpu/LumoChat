from typing import Optional
from uuid import UUID
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.models import Tenant, User, AuditLog
from app.repositories.base import TenantRepository

class TenantSystemRepository:
    """System-level repository for managing root Tenant entities."""
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_slug(self, slug: str) -> Optional[Tenant]:
        stmt = select(Tenant).where(Tenant.slug == slug)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

class UserRepository(TenantRepository[User]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(User, session, tenant_id)

    async def get_by_email(self, email: str) -> Optional[User]:
        stmt = select(User).where(
            User.tenant_id == self.tenant_id,
            User.email == email
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

class AuditLogRepository(TenantRepository[AuditLog]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(AuditLog, session, tenant_id)
