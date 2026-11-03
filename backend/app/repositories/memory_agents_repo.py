from typing import List, Optional, Sequence
from uuid import UUID
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ai_agents import Agent, AgentRun, AgentTool, Memory
from app.repositories.base import TenantRepository
from app.schemas.memory_agents import MemoryRecallHit

class MemoryRepository(TenantRepository[Memory]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(Memory, session, tenant_id)

    async def list_for_user(
        self, user_id: UUID, limit: int = 50, offset: int = 0
    ) -> Sequence[Memory]:
        stmt = (
            select(Memory)
            .where(Memory.tenant_id == self.tenant_id, Memory.user_id == user_id)
            .order_by(Memory.importance_score.desc(), Memory.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def recall_relevant_memories(
        self,
        user_id: UUID,
        query_embedding: List[float],
        top_k: int = 5,
        min_similarity: float = 0.20,
    ) -> List[MemoryRecallHit]:
        """Executes a hybrid pgvector HNSW cosine similarity + importance score ranking query."""
        vector_literal = "[" + ",".join(f"{v:.6f}" for v in query_embedding) + "]"

        sql = text(
            """
            SELECT
                m.id AS id,
                m.memory_text AS memory_text,
                m.importance_score AS importance_score,
                m.created_at AS created_at,
                (1.0 - (m.embedding <=> CAST(:query_vec AS vector))) AS cosine_similarity,
                (
                    0.75 * (1.0 - (m.embedding <=> CAST(:query_vec AS vector)))
                    + 0.25 * m.importance_score
                ) AS hybrid_rank_score
            FROM memories m
            WHERE m.tenant_id = CAST(:tenant_id AS uuid)
              AND m.user_id = CAST(:user_id AS uuid)
              AND m.embedding IS NOT NULL
              AND (1.0 - (m.embedding <=> CAST(:query_vec AS vector))) >= :min_sim
            ORDER BY hybrid_rank_score DESC
            LIMIT :top_k
            """
        )

        result = await self.session.execute(
            sql,
            {
                "tenant_id": str(self.tenant_id),
                "user_id": str(user_id),
                "query_vec": vector_literal,
                "min_sim": min_similarity,
                "top_k": top_k,
            },
        )
        rows = result.mappings().all()

        return [
            MemoryRecallHit(
                id=row["id"],
                memory_text=row["memory_text"],
                importance_score=round(float(row["importance_score"]), 4),
                cosine_similarity=round(float(row["cosine_similarity"]), 4),
                hybrid_rank_score=round(float(row["hybrid_rank_score"]), 4),
                created_at=row["created_at"],
            )
            for row in rows
        ]

class AgentRepository(TenantRepository[Agent]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(Agent, session, tenant_id)

    async def list_for_creator(self, creator_id: UUID) -> Sequence[Agent]:
        stmt = (
            select(Agent)
            .where(Agent.tenant_id == self.tenant_id, Agent.creator_id == creator_id)
            .order_by(Agent.created_at.desc())
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

class AgentToolRepository(TenantRepository[AgentTool]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(AgentTool, session, tenant_id)

    async def list_for_agent(self, agent_id: UUID) -> Sequence[AgentTool]:
        stmt = (
            select(AgentTool)
            .where(AgentTool.tenant_id == self.tenant_id, AgentTool.agent_id == agent_id)
            .order_by(AgentTool.created_at.asc())
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

class AgentRunRepository(TenantRepository[AgentRun]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(AgentRun, session, tenant_id)

    async def list_for_agent(
        self, agent_id: UUID, user_id: Optional[UUID] = None, limit: int = 25
    ) -> Sequence[AgentRun]:
        stmt = select(AgentRun).where(
            AgentRun.tenant_id == self.tenant_id,
            AgentRun.agent_id == agent_id,
        )
        if user_id is not None:
            stmt = stmt.where(AgentRun.user_id == user_id)
        stmt = stmt.order_by(AgentRun.created_at.desc()).limit(limit)
        result = await self.session.execute(stmt)
        return result.scalars().all()
