from typing import Dict, List, Optional, Sequence
from uuid import UUID
from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chat import (
    Workspace,
    Project,
    Conversation,
    Message,
    SharedConversation,
)
from app.repositories.base import TenantRepository

class WorkspaceRepository(TenantRepository[Workspace]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(Workspace, session, tenant_id)

    async def list_for_owner(self, owner_id: UUID) -> Sequence[Workspace]:
        stmt = (
            select(Workspace)
            .where(Workspace.tenant_id == self.tenant_id, Workspace.owner_id == owner_id)
            .order_by(Workspace.created_at.asc())
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

class ProjectRepository(TenantRepository[Project]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(Project, session, tenant_id)

    async def list_by_workspace(self, workspace_id: UUID) -> Sequence[Project]:
        stmt = (
            select(Project)
            .where(Project.tenant_id == self.tenant_id, Project.workspace_id == workspace_id)
            .order_by(Project.created_at.asc())
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

class ConversationRepository(TenantRepository[Conversation]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(Conversation, session, tenant_id)

    async def get_user_conversation(
        self, conversation_id: UUID, user_id: UUID
    ) -> Optional[Conversation]:
        stmt = select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.tenant_id == self.tenant_id,
            Conversation.user_id == user_id,
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_user_conversations(
        self,
        user_id: UUID,
        project_id: Optional[UUID] = None,
        include_archived: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> Sequence[Conversation]:
        stmt = select(Conversation).where(
            Conversation.tenant_id == self.tenant_id,
            Conversation.user_id == user_id,
        )
        if not include_archived:
            stmt = stmt.where(Conversation.is_archived.is_(False))
        if project_id is not None:
            stmt = stmt.where(Conversation.project_id == project_id)

        stmt = (
            stmt.order_by(desc(Conversation.is_pinned), desc(Conversation.updated_at))
            .limit(limit)
            .offset(offset)
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

class MessageRepository(TenantRepository[Message]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(Message, session, tenant_id)

    async def list_all_for_conversation(self, conversation_id: UUID) -> List[Message]:
        stmt = (
            select(Message)
            .where(
                Message.tenant_id == self.tenant_id,
                Message.conversation_id == conversation_id,
            )
            .order_by(Message.created_at.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def resolve_branch_lineage(
        self, conversation_id: UUID, leaf_message_id: Optional[UUID] = None
    ) -> List[Message]:
        """Reconstructs the exact root-to-leaf message chain for any branch."""
        all_msgs = await self.list_all_for_conversation(conversation_id)
        if not all_msgs:
            return []

        by_id: Dict[UUID, Message] = {m.id: m for m in all_msgs}
        target_leaf = by_id.get(leaf_message_id) if leaf_message_id else all_msgs[-1]
        if target_leaf is None:
            raise ValueError(f"Parent message {leaf_message_id} not found in conversation.")

        chain: List[Message] = []
        cursor: Optional[Message] = target_leaf
        visited = set()

        while cursor is not None and cursor.id not in visited:
            visited.add(cursor.id)
            chain.append(cursor)
            cursor = by_id.get(cursor.parent_message_id) if cursor.parent_message_id else None

        chain.reverse()
        return chain

class SharedConversationRepository(TenantRepository[SharedConversation]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(SharedConversation, session, tenant_id)

    async def get_by_slug(self, share_slug: str) -> Optional[SharedConversation]:
        stmt = select(SharedConversation).where(SharedConversation.share_slug == share_slug)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()
