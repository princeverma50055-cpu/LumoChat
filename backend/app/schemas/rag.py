from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field

# --- Libraries ---
class LibraryCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=2000)

class LibraryUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=2000)

class LibraryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    user_id: UUID
    name: str
    description: Optional[str]
    created_at: datetime

# --- Documents & Chunks ---
class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    library_id: UUID
    title: str
    mime_type: str
    size_bytes: int
    content_hash: str
    status: Literal["processing", "indexed", "failed"]
    created_at: datetime

class DocumentChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    document_id: UUID
    chunk_index: int
    content: str
    token_count: int
    metadata_json: Dict[str, Any]
    created_at: datetime

class DocumentIngestResponse(BaseModel):
    document: DocumentOut
    chunks_created: int
    deduplicated: bool = False

# --- Semantic Vector Retrieval & Citations ---
class SemanticSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8000)
    library_ids: Optional[List[UUID]] = Field(
        default=None,
        description="Optional filter restricting retrieval to specific LUMO libraries.",
    )
    top_k: int = Field(default=5, ge=1, le=25)
    min_relevance_score: float = Field(default=0.25, ge=0.0, le=1.0)

class RetrievedChunkHit(BaseModel):
    chunk_id: UUID
    document_id: UUID
    library_id: UUID
    document_title: str
    chunk_index: int
    content: str
    token_count: int
    relevance_score: float = Field(..., description="Cosine similarity score in [0, 1]")
    metadata_json: Dict[str, Any] = Field(default_factory=dict)

class SemanticSearchResponse(BaseModel):
    query: str
    embedding_model: str
    hits: List[RetrievedChunkHit]

class CitationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    message_id: UUID
    chunk_id: UUID
    relevance_score: float
    created_at: datetime
