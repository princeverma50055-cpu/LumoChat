from typing import List
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies.auth import get_current_user
from app.code.sandbox import SecurityViolationError
from app.db.session import get_db_session
from app.models.core import User
from app.repositories.search_code_repo import CodeSandboxRepository, SearchQueryRepository
from app.schemas.search_code import (
    CodeExecutionRequest,
    CodeSandboxOut,
    SandboxExecutionResult,
    SearchQueryHistoryOut,
    WebSearchRequest,
    WebSearchResponse,
)
from app.services.search_code_service import LumoCodeService, LumoSearchService

router = APIRouter(tags=["LUMO SEARCH & CODE"])

@router.post("/api/v1/search", response_model=WebSearchResponse, status_code=status.HTTP_200_OK)
async def perform_web_search(
    payload: WebSearchRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> WebSearchResponse:
    service = LumoSearchService(session, current_user.tenant_id, current_user.id)
    return await service.execute_search(payload)

@router.get("/api/v1/search/history", response_model=List[SearchQueryHistoryOut])
async def list_search_history(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[SearchQueryHistoryOut]:
    repo = SearchQueryRepository(session, current_user.tenant_id)
    items = await repo.list_for_user(current_user.id)
    return [SearchQueryHistoryOut.model_validate(i) for i in items]

@router.post("/api/v1/code/execute", response_model=SandboxExecutionResult, status_code=status.HTTP_200_OK)
async def execute_code_sandbox(
    payload: CodeExecutionRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> SandboxExecutionResult:
    service = LumoCodeService(session, current_user.tenant_id, current_user.id)
    try:
        return await service.execute_code(payload)
    except SecurityViolationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

@router.get("/api/v1/code/sandboxes", response_model=List[CodeSandboxOut])
async def list_code_sandboxes(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[CodeSandboxOut]:
    repo = CodeSandboxRepository(session, current_user.tenant_id)
    items = await repo.list_for_user(current_user.id)
    return [CodeSandboxOut.model_validate(i) for i in items]
