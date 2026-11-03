from typing import List, Optional, Sequence
from uuid import UUID
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.rag import (
    Citation,
    Document,
    DocumentChunk,
    DocumentEmbedding,
    Library,
)
from app.repositories.base import TenantRepository
from app.schemas.rag import RetrievedChunkHit

class LibraryRepository(TenantRepository[Library]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(Library, session, tenant_id)

    async def list_for_user(self, user_id: UUID) -> Sequence[Library]:
        stmt = (
            select(Library)
            .where(Library.tenant_id == self.tenant_id, Library.user_id == user_id)
            .order_by(Library.created_at.desc())
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

class DocumentRepository(TenantRepository[Document]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(Document, session, tenant_id)

    async def get_by_hash_in_library(
        self, library_id: UUID, content_hash: str
    ) -> Optional[Document]:
        stmt = select(Document).where(
            Document.tenant_id == self.tenant_id,
            Document.library_id == library_id,
            Document.content_hash == content_hash,
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_library(self, library_id: UUID) -> Sequence[Document]:
        stmt = (
            select(Document)
            .where(
                Document.tenant_id == self.tenant_id,
                Document.library_id == library_id,
            )
            .order_by(Document.created_at.desc())
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

class DocumentChunkRepository(TenantRepository[DocumentChunk]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(DocumentChunk, session, tenant_id)

    async def list_by_document(self, document_id: UUID) -> Sequence[DocumentChunk]:
        stmt = (
            select(DocumentChunk)
            .where(
                DocumentChunk.tenant_id == self.tenant_id,
                DocumentChunk.document_id == document_id,
            )
            .order_by(DocumentChunk.chunk_index.asc())
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

class EmbeddingRepository(TenantRepository[DocumentEmbedding]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(DocumentEmbedding, session, tenant_id)

    async def search_similar_chunks(
        self,
        query_embedding: List[float],
        library_ids: Optional[List[UUID]] = None,
        top_k: int = 5,
        min_relevance_score: float = 0.25,
    ) -> List[RetrievedChunkHit]:
        """Executes a tenant-isolated pgvector HNSW cosine similarity search."""
        vector_literal = "[" + ",".join(f"{v:.6f}" for v in query_embedding) + "]"

        library_filter_sql = ""
        params: dict = {
            "tenant_id": str(self.tenant_id),
            "query_vec": vector_literal,
            "min_score": min_relevance_score,
            "top_k": top_k,
        }

        if library_ids:
            lib_Placeholders = ", ".join(f":lib_{i}" for i in range(len(library_ids)))
            library_filter_sql = f"AND d.library_id IN ({lib_Placeholders})"
            for i, lid in enumerate(library_ids):
                params[f"lib_{i}"] = str(lid)

        sql = text(
            f"""
            SELECT
                dc.id AS chunk_id,
                dc.document_id AS document_id,
                d.library_id AS library_id,
                d.title AS document_title,
                dc.chunk_index AS chunk_index,
                dc.content AS content,
                dc.token_count AS token_count,
                dc.metadata_json AS metadata_json,
                (1.0 - (de.embedding <=> CAST(:query_vec AS vector))) AS relevance_score
            FROM document_embeddings de
            JOIN document_chunks dc ON dc.id = de.chunk_id
            JOIN documents d ON d.id = dc.document_id
            WHERE de.tenant_id = CAST(:tenant_id AS uuid)
              AND d.status = 'indexed'
              {library_filter_sql}
              AND (1.0 - (de.embedding <=> CAST(:query_vec AS vector))) >= :min_score
            ORDER BY de.embedding <=> CAST(:query_vec AS vector) ASC
            LIMIT :top_k
            """
        )

        result = await self.session.execute(sql, params)
        rows = result.mappings().all()

        return [
            RetrievedChunkHit(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                library_id=row["library_id"],
                document_title=row["document_title"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                token_count=row["token_count"],
                relevance_score=round(float(row["relevance_score"]), 4),
                metadata_json=row["metadata_json"] or {},
            )
            for row in rows
        ]

class CitationRepository(TenantRepository[Citation]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(Citation, session, tenant_id)

    async def list_for_message(self, message_id: UUID) -> Sequence[Citation]:
        stmt = (
            select(Citation)
            .where(Citation.tenant_id == self.tenant_id, Citation.message_id == message_id)
            .order_by(Citation.relevance_score.desc())
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()
