from typing import List
from uuid import UUID
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies.auth import get_current_user
from app.db.session import get_db_session
from app.models.core import User
from app.repositories.rag_repo import (
    DocumentChunkRepository,
    DocumentRepository,
    LibraryRepository,
)
from app.schemas.rag import (
    DocumentChunkOut,
    DocumentIngestResponse,
    DocumentOut,
    LibraryCreate,
    LibraryOut,
    SemanticSearchRequest,
    SemanticSearchResponse,
)
from app.services.rag_service import LumoRAGService

router = APIRouter(prefix="/api/v1/library", tags=["LUMO LIBRARY & RAG"])

@router.post("/libraries", response_model=LibraryOut, status_code=status.HTTP_201_CREATED)
async def create_library(
    payload: LibraryCreate,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> LibraryOut:
    repo = LibraryRepository(session, current_user.tenant_id)
    lib = await repo.create(
        user_id=current_user.id,
        name=payload.name,
        description=payload.description,
    )
    await session.commit()
    return LibraryOut.model_validate(lib)

@router.get("/libraries", response_model=List[LibraryOut])
async def list_libraries(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[LibraryOut]:
    repo = LibraryRepository(session, current_user.tenant_id)
    libs = await repo.list_for_user(current_user.id)
    return [LibraryOut.model_validate(lib) for lib in libs]

@router.post(
    "/libraries/{library_id}/documents",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_and_index_document(
    library_id: UUID,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentIngestResponse:
    raw_bytes = await file.read()
    service = LumoRAGService(session, current_user.tenant_id, current_user.id)
    try:
        return await service.ingest_file(
            library_id=library_id,
            filename=file.filename or "untitled.txt",
            raw_bytes=raw_bytes,
            mime_type=file.content_type or "application/octet-stream",
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

@router.get("/libraries/{library_id}/documents", response_model=List[DocumentOut])
async def list_library_documents(
    library_id: UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[DocumentOut]:
    lib_repo = LibraryRepository(session, current_user.tenant_id)
    lib = await lib_repo.get_by_id(library_id)
    if lib is None or lib.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Library not found")

    doc_repo = DocumentRepository(session, current_user.tenant_id)
    docs = await doc_repo.list_by_library(library_id)
    return [DocumentOut.model_validate(d) for d in docs]

@router.get("/documents/{document_id}/chunks", response_model=List[DocumentChunkOut])
async def list_document_chunks(
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[DocumentChunkOut]:
    chunk_repo = DocumentChunkRepository(session, current_user.tenant_id)
    chunks = await chunk_repo.list_by_document(document_id)
    return [DocumentChunkOut.model_validate(c) for c in chunks]

@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> None:
    doc_repo = DocumentRepository(session, current_user.tenant_id)
    deleted = await doc_repo.delete_by_id(document_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    await session.commit()

@router.post("/search", response_model=SemanticSearchResponse, status_code=status.HTTP_200_OK)
async def search_library_vectors(
    payload: SemanticSearchRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> SemanticSearchResponse:
    service = LumoRAGService(session, current_user.tenant_id, current_user.id)
    return await service.semantic_search(payload)
