from __future__ import annotations

from typing import Any, Generic, Optional, Sequence, Type, TypeVar
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Base

ModelType = TypeVar("ModelType", bound=Base)


class TenantRepository(Generic[ModelType]):
    """Generic async repository enforcing strict multi-tenant row isolation."""

    def __init__(
        self,
        model: Type[ModelType],
        session: AsyncSession,
        tenant_id: UUID,
    ) -> None:
        self.model = model
        self.session = session
        self.tenant_id = tenant_id

    async def create(self, **kwargs: Any) -> ModelType:
        if hasattr(self.model, "tenant_id") and "tenant_id" not in kwargs:
            kwargs["tenant_id"] = self.tenant_id
        instance = self.model(**kwargs)
        self.session.add(instance)
        await self.session.flush()
        return instance

    async def get_by_id(self, entity_id: UUID) -> Optional[ModelType]:
        stmt = select(self.model).where(self.model.id == entity_id)
        if hasattr(self.model, "tenant_id"):
            stmt = stmt.where(getattr(self.model, "tenant_id") == self.tenant_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_all(self, limit: int = 100, offset: int = 0) -> Sequence[ModelType]:
        stmt = select(self.model)
        if hasattr(self.model, "tenant_id"):
            stmt = stmt.where(getattr(self.model, "tenant_id") == self.tenant_id)
        stmt = stmt.limit(limit).offset(offset)
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def delete_by_id(self, entity_id: UUID) -> bool:
        stmt = delete(self.model).where(self.model.id == entity_id)
        if hasattr(self.model, "tenant_id"):
            stmt = stmt.where(getattr(self.model, "tenant_id") == self.tenant_id)
        result = await self.session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)
