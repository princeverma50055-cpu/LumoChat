from typing import Sequence
from uuid import UUID
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ai_agents import CodeSandbox, SearchQuery
from app.repositories.base import TenantRepository

class SearchQueryRepository(TenantRepository[SearchQuery]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(SearchQuery, session, tenant_id)

    async def list_for_user(
        self, user_id: UUID, limit: int = 30, offset: int = 0
    ) -> Sequence[SearchQuery]:
        stmt = (
            select(SearchQuery)
            .where(
                SearchQuery.tenant_id == self.tenant_id,
                SearchQuery.user_id == user_id,
            )
            .order_by(SearchQuery.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

class CodeSandboxRepository(TenantRepository[CodeSandbox]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(CodeSandbox, session, tenant_id)

    async def list_for_user(
        self, user_id: UUID, limit: int = 30, offset: int = 0
    ) -> Sequence[CodeSandbox]:
        stmt = (
            select(CodeSandbox)
            .where(
                CodeSandbox.tenant_id == self.tenant_id,
                CodeSandbox.user_id == user_id,
            )
            .order_by(CodeSandbox.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()
