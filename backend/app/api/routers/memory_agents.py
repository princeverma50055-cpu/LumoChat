from typing import List
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies.auth import get_current_user
from app.db.session import get_db_session
from app.models.core import User
from app.repositories.memory_agents_repo import AgentRunRepository
from app.schemas.memory_agents import (
    AgentCreateRequest,
    AgentOut,
    AgentRunCreateRequest,
    AgentRunOut,
    MemoryAutoExtractRequest,
    MemoryCreateRequest,
    MemoryOut,
    MemoryRecallRequest,
    MemoryRecallResponse,
    MemoryUpdateRequest,
)
from app.services.memory_agents_service import LumoAgentService, LumoMemoryService

router = APIRouter(tags=["LUMO MEMORY & AGENTS"])


# --- LUMO DB MEMORY Endpoints (non-colliding with studio /api/v1/memory/recall) ---
@router.post("/api/v1/memory", response_model=MemoryOut, status_code=status.HTTP_201_CREATED)
async def create_user_memory(
    payload: MemoryCreateRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> MemoryOut:
    service = LumoMemoryService(session, current_user.tenant_id, current_user.id)
    return await service.create_memory(payload)


@router.get("/api/v1/memory", response_model=List[MemoryOut])
async def list_user_memories(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[MemoryOut]:
    service = LumoMemoryService(session, current_user.tenant_id, current_user.id)
    return await service.list_memories()


@router.patch("/api/v1/memory/{memory_id}", response_model=MemoryOut)
async def update_user_memory(
    memory_id: UUID,
    payload: MemoryUpdateRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> MemoryOut:
    service = LumoMemoryService(session, current_user.tenant_id, current_user.id)
    try:
        return await service.update_memory(memory_id, payload)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete("/api/v1/memory/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user_memory(
    memory_id: UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> None:
    service = LumoMemoryService(session, current_user.tenant_id, current_user.id)
    try:
        await service.delete_memory(memory_id)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/api/v1/memory/semantic-recall", response_model=MemoryRecallResponse)
@router.post("/api/v1/memory-agents/recall", response_model=MemoryRecallResponse)
async def recall_semantic_memories(
    payload: MemoryRecallRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> MemoryRecallResponse:
    service = LumoMemoryService(session, current_user.tenant_id, current_user.id)
    return await service.recall(payload)


@router.post("/api/v1/memory/auto-extract", response_model=List[MemoryOut])
async def auto_extract_turn_memories(
    payload: MemoryAutoExtractRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[MemoryOut]:
    service = LumoMemoryService(session, current_user.tenant_id, current_user.id)
    return await service.auto_extract_from_turn(payload.user_message)


# --- LUMO AGENTS Endpoints ---
@router.post("/api/v1/agents", response_model=AgentOut, status_code=status.HTTP_201_CREATED)
async def create_custom_agent(
    payload: AgentCreateRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> AgentOut:
    service = LumoAgentService(session, current_user.tenant_id, current_user.id)
    return await service.create_agent(payload)


@router.get("/api/v1/agents", response_model=List[AgentOut])
async def list_custom_agents(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[AgentOut]:
    service = LumoAgentService(session, current_user.tenant_id, current_user.id)
    return await service.list_agents()


@router.post(
    "/api/v1/agents/{agent_id}/runs",
    response_model=AgentRunOut,
    status_code=status.HTTP_201_CREATED,
)
async def execute_agent_goal(
    agent_id: UUID,
    payload: AgentRunCreateRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> AgentRunOut:
    service = LumoAgentService(session, current_user.tenant_id, current_user.id)
    try:
        return await service.execute_agent_run(agent_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/api/v1/agents/{agent_id}/runs", response_model=List[AgentRunOut])
async def list_agent_runs(
    agent_id: UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[AgentRunOut]:
    repo = AgentRunRepository(session, current_user.tenant_id)
    runs = await repo.list_for_agent(agent_id, user_id=current_user.id)
    return [AgentRunOut.model_validate(r) for r in runs]
