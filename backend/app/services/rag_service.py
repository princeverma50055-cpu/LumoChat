from typing import List, Optional, Tuple
from uuid import UUID
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.rag import Citation, Document
from app.rag.chunker import SemanticChunker, semantic_chunker
from app.rag.embedder import LocalEmbeddingGenerator, embedding_generator
from app.rag.parser import MultiFormatDocumentParser, document_parser
from app.repositories.rag_repo import (
    CitationRepository,
    DocumentChunkRepository,
    DocumentRepository,
    EmbeddingRepository,
    LibraryRepository,
)
from app.schemas.rag import (
    DocumentIngestResponse,
    DocumentOut,
    RetrievedChunkHit,
    SemanticSearchRequest,
    SemanticSearchResponse,
)

class LumoRAGService:
    def __init__(
        self,
        session: AsyncSession,
        tenant_id: UUID,
        user_id: UUID,
        parser: MultiFormatDocumentParser = document_parser,
        chunker: SemanticChunker = semantic_chunker,
        embedder: LocalEmbeddingGenerator = embedding_generator,
    ):
        self.session = session
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.parser = parser
        self.chunker = chunker
        self.embedder = embedder

        self.lib_repo = LibraryRepository(session, tenant_id)
        self.doc_repo = DocumentRepository(session, tenant_id)
        self.chunk_repo = DocumentChunkRepository(session, tenant_id)
        self.embed_repo = EmbeddingRepository(session, tenant_id)
        self.citation_repo = CitationRepository(session, tenant_id)

    async def ingest_file(
        self,
        library_id: UUID,
        filename: str,
        raw_bytes: bytes,
        mime_type: str = "application/octet-stream",
    ) -> DocumentIngestResponse:
        # 1. Verify library belongs to tenant & user
        library = await self.lib_repo.get_by_id(library_id)
        if library is None or library.user_id != self.user_id:
            raise PermissionError("Target LUMO Library not found or access denied.")

        # 2. Parse document & compute SHA-256 content hash
        parsed = self.parser.parse_bytes(filename=filename, raw_bytes=raw_bytes, mime_type=mime_type)

        # 3. Check for existing identical document in the same library (idempotent deduplication)
        existing_doc = await self.doc_repo.get_by_hash_in_library(
            library_id=library_id, content_hash=parsed.content_hash
        )
        if existing_doc is not None:
            existing_chunks = await self.chunk_repo.list_by_document(existing_doc.id)
            return DocumentIngestResponse(
                document=DocumentOut.model_validate(existing_doc),
                chunks_created=len(existing_chunks),
                deduplicated=True,
            )

        # 4. Create Document record
        doc: Document = await self.doc_repo.create(
            library_id=library_id,
            title=parsed.title,
            mime_type=parsed.mime_type,
            size_bytes=parsed.size_bytes,
            content_hash=parsed.content_hash,
            status="indexed",
        )

        # 5. Chunk text semantically
        semantic_chunks = self.chunker.chunk_document(
            text=parsed.text,
            base_metadata={"source_title": parsed.title, **parsed.metadata},
        )

        # 6. Persist chunks & batch-compute 1536-d embeddings
        chunk_records = []
        for sc in semantic_chunks:
            db_chunk = await self.chunk_repo.create(
                document_id=doc.id,
                chunk_index=sc.chunk_index,
                content=sc.content,
                token_count=sc.token_count,
                metadata_json=sc.metadata,
            )
            chunk_records.append(db_chunk)

        vectors = await self.embedder.embed_texts([c.content for c in chunk_records])
        for db_chunk, vec in zip(chunk_records, vectors):
            await self.embed_repo.create(
                chunk_id=db_chunk.id,
                embedding_model=self.embedder.model_name,
                embedding=vec,
            )

        await self.session.commit()
        await self.session.refresh(doc)

        return DocumentIngestResponse(
            document=DocumentOut.model_validate(doc),
            chunks_created=len(chunk_records),
            deduplicated=False,
        )

    async def semantic_search(self, request: SemanticSearchRequest) -> SemanticSearchResponse:
        query_vec = await self.embedder.embed_query(request.query)
        hits = await self.embed_repo.search_similar_chunks(
            query_embedding=query_vec,
            library_ids=request.library_ids,
            top_k=request.top_k,
            min_relevance_score=request.min_relevance_score,
        )
        return SemanticSearchResponse(
            query=request.query,
            embedding_model=self.embedder.model_name,
            hits=hits,
        )

    async def retrieve_and_record_citations(
        self,
        query: str,
        message_id: Optional[UUID] = None,
        library_ids: Optional[List[UUID]] = None,
        top_k: int = 4,
    ) -> Tuple[List[str], List[Citation]]:
        """Retrieves formatted RAG prompt chunks and optionally binds Citation rows to a message."""
        search_res = await self.semantic_search(
            SemanticSearchRequest(query=query, library_ids=library_ids, top_k=top_k)
        )
        formatted_blocks: List[str] = []
        saved_citations: List[Citation] = []

        for idx, hit in enumerate(search_res.hits, start=1):
            formatted_blocks.append(
                f"[{idx}] Source: {hit.document_title} (Chunk #{hit.chunk_index}, "
                f"Score: {hit.relevance_score:.2f})\n{hit.content}"
            )
            if message_id is not None:
                cit = await self.citation_repo.create(
                    message_id=message_id,
                    chunk_id=hit.chunk_id,
                    relevance_score=hit.relevance_score,
                )
                saved_citations.append(cit)

        if saved_citations:
            await self.session.commit()

        return formatted_blocks, saved_citations
