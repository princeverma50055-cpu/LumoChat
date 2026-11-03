from typing import Sequence
from uuid import UUID
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ai_agents import VoiceSession
from app.models.chat import MessageAttachment
from app.repositories.base import TenantRepository

class VoiceSessionRepository(TenantRepository[VoiceSession]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(VoiceSession, session, tenant_id)

    async def list_for_user(
        self, user_id: UUID, limit: int = 30, offset: int = 0
    ) -> Sequence[VoiceSession]:
        stmt = (
            select(VoiceSession)
            .where(
                VoiceSession.tenant_id == self.tenant_id,
                VoiceSession.user_id == user_id,
            )
            .order_by(VoiceSession.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def get_total_duration_seconds(self, user_id: UUID) -> int:
        stmt = select(func.coalesce(func.sum(VoiceSession.duration_seconds), 0)).where(
            VoiceSession.tenant_id == self.tenant_id,
            VoiceSession.user_id == user_id,
        )
        result = await self.session.execute(stmt)
        return int(result.scalar_one() or 0)

class VisionAttachmentRepository(TenantRepository[MessageAttachment]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(MessageAttachment, session, tenant_id)

    async def list_for_message(self, message_id: UUID) -> Sequence[MessageAttachment]:
        stmt = (
            select(MessageAttachment)
            .where(
                MessageAttachment.tenant_id == self.tenant_id,
                MessageAttachment.message_id == message_id,
            )
            .order_by(MessageAttachment.created_at.asc())
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()
