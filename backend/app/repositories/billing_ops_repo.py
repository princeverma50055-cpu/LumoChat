from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence
from uuid import UUID
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.billing_ops import Invoice, Subscription, SubscriptionPlan
from app.models.chat import Conversation, Message
from app.repositories.base import TenantRepository

class SubscriptionPlanRepository:
    """Global repository for reading system-wide subscription plans."""
    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_all_plans(self) -> Sequence[SubscriptionPlan]:
        stmt = select(SubscriptionPlan).order_by(SubscriptionPlan.price_inr_paise.asc())
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def get_by_slug(self, slug: str) -> Optional[SubscriptionPlan]:
        stmt = select(SubscriptionPlan).where(SubscriptionPlan.slug == slug)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_id(self, plan_id: UUID) -> Optional[SubscriptionPlan]:
        stmt = select(SubscriptionPlan).where(SubscriptionPlan.id == plan_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

class SubscriptionRepository(TenantRepository[Subscription]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(Subscription, session, tenant_id)

    async def get_active_for_user(self, user_id: UUID) -> Optional[Subscription]:
        stmt = (
            select(Subscription)
            .where(
                Subscription.tenant_id == self.tenant_id,
                Subscription.user_id == user_id,
                Subscription.status == "active",
            )
            .order_by(Subscription.created_at.desc())
            .limit(1)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def sum_user_tokens_since(self, user_id: UUID, period_start: datetime) -> int:
        """Aggregates total tokens consumed by user across all conversation turns in the billing window."""
        stmt = (
            select(func.coalesce(func.sum(Message.token_count), 0))
            .join(Conversation, Conversation.id == Message.conversation_id)
            .where(
                Message.tenant_id == self.tenant_id,
                Conversation.user_id == user_id,
                Message.created_at >= period_start,
            )
        )
        result = await self.session.execute(stmt)
        return int(result.scalar_one() or 0)

class InvoiceRepository(TenantRepository[Invoice]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(Invoice, session, tenant_id)

    async def list_for_user(self, user_id: UUID, limit: int = 25) -> Sequence[Invoice]:
        stmt = (
            select(Invoice)
            .join(Subscription, Subscription.id == Invoice.subscription_id)
            .where(
                Invoice.tenant_id == self.tenant_id,
                Subscription.user_id == user_id,
            )
            .order_by(Invoice.issued_at.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()
