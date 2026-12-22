from __future__ import annotations

import json
import logging
import uuid
from typing import AsyncGenerator, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.lumo_adapter import (
    OFFICIAL_MODEL_ID,
    LumoInferenceUnavailableError,
    lumo_inference_adapter,
)
from app.ai.registry import model_registry
from app.api.dependencies.auth import get_current_user
from app.api.dependencies.quota import enforce_monthly_token_quota
from app.api.dependencies.rate_limit import rate_limit
from app.db.session import get_db_session
from app.models.core import User
from app.repositories.chat_repo import (
    ConversationRepository,
    MessageRepository,
    ProjectRepository,
    WorkspaceRepository,
)
from app.schemas.chat import (
    ConversationCreate,
    ConversationOut,
    ConversationThreadOut,
    ConversationUpdate,
    MessageEditBranchRequest,
    MessageOut,
    MessageSendRequest,
    ProjectCreate,
    ProjectOut,
    ShareConversationCreate,
    SharedConversationOut,
    WorkspaceCreate,
    WorkspaceOut,
)
from app.services.chat_service import LumoChatService

logger = logging.getLogger("lumo.api.chat")

router = APIRouter(prefix="/api/v1/chat", tags=["LUMO CHAT"])


def _resolve_official_slug_or_400(raw_slug: Optional[str]) -> str:
    try:
        return model_registry.get_model(raw_slug or OFFICIAL_MODEL_ID).slug
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/workspaces", response_model=WorkspaceOut, status_code=status.HTTP_201_CREATED)
async def create_workspace(
    payload: WorkspaceCreate,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> WorkspaceOut:
    repo = WorkspaceRepository(session, current_user.tenant_id)
    ws = await repo.create(owner_id=current_user.id, name=payload.name)
    await session.commit()
    return WorkspaceOut.model_validate(ws)


@router.get("/workspaces", response_model=List[WorkspaceOut])
async def list_workspaces(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[WorkspaceOut]:
    repo = WorkspaceRepository(session, current_user.tenant_id)
    items = await repo.list_for_owner(current_user.id)
    return [WorkspaceOut.model_validate(w) for w in items]


@router.post("/projects", response_model=ProjectOut, status_code=status.HTTP_201_CREATED)
async def create_project(
    payload: ProjectCreate,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> ProjectOut:
    repo = ProjectRepository(session, current_user.tenant_id)
    proj = await repo.create(
        workspace_id=payload.workspace_id,
        name=payload.name,
        system_prompt=payload.system_prompt,
    )
    await session.commit()
    return ProjectOut.model_validate(proj)


@router.post("/conversations", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
async def create_conversation(
    payload: ConversationCreate,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> ConversationOut:
    official_slug = _resolve_official_slug_or_400(payload.model_slug)
    repo = ConversationRepository(session, current_user.tenant_id)
    conv = await repo.create(
        user_id=current_user.id,
        project_id=payload.project_id,
        title=payload.title,
        model_slug=official_slug,
    )
    await session.commit()
    return ConversationOut.model_validate(conv)


@router.get("/conversations", response_model=List[ConversationOut])
async def list_conversations(
    project_id: Optional[UUID] = Query(default=None),
    include_archived: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[ConversationOut]:
    repo = ConversationRepository(session, current_user.tenant_id)
    convs = await repo.list_user_conversations(
        user_id=current_user.id,
        project_id=project_id,
        include_archived=include_archived,
    )
    return [ConversationOut.model_validate(c) for c in convs]


@router.get("/conversations/{conversation_id}", response_model=ConversationThreadOut)
async def get_conversation_thread(
    conversation_id: UUID,
    leaf_message_id: Optional[UUID] = Query(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> ConversationThreadOut:
    conv_repo = ConversationRepository(session, current_user.tenant_id)
    msg_repo = MessageRepository(session, current_user.tenant_id)

    conv = await conv_repo.get_user_conversation(conversation_id, current_user.id)
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    all_msgs = await msg_repo.list_all_for_conversation(conversation_id)
    branch_msgs = await msg_repo.resolve_branch_lineage(conversation_id, leaf_message_id)

    return ConversationThreadOut(
        conversation=ConversationOut.model_validate(conv),
        active_branch_messages=[MessageOut.model_validate(m) for m in branch_msgs],
        total_messages_in_tree=len(all_msgs),
    )


@router.patch("/conversations/{conversation_id}", response_model=ConversationOut)
async def update_conversation(
    conversation_id: UUID,
    payload: ConversationUpdate,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> ConversationOut:
    conv_repo = ConversationRepository(session, current_user.tenant_id)
    conv = await conv_repo.get_user_conversation(conversation_id, current_user.id)
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    updates = payload.model_dump(exclude_unset=True)
    if "model_slug" in updates and updates["model_slug"] is not None:
        updates["model_slug"] = _resolve_official_slug_or_400(updates["model_slug"])

    for field_name, val in updates.items():
        setattr(conv, field_name, val)

    await session.commit()
    await session.refresh(conv)
    return ConversationOut.model_validate(conv)


@router.post(
    "/conversations/{conversation_id}/messages/stream",
    dependencies=[Depends(rate_limit(max_requests=30, window_seconds=60, scope="chat_stream"))],
)
async def send_message_stream(
    conversation_id: UUID,
    payload: MessageSendRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    _quota=Depends(enforce_monthly_token_quota),
    session: AsyncSession = Depends(get_db_session),
) -> StreamingResponse:
    if payload.model_slug:
        _resolve_official_slug_or_400(payload.model_slug)

    req_id = (request.headers.get("X-Correlation-ID") or "").strip() or f"chat-{uuid.uuid4().hex[:12]}"
    service = LumoChatService(session, current_user.tenant_id, current_user.id)

    async def sse_generator() -> AsyncGenerator[str, None]:
        try:
            async for packet in service.stream_turn(conversation_id, payload, request_id=req_id):
                if await request.is_disconnected():
                    lumo_inference_adapter.cancel_request(req_id)
                    break
                yield f"event: {packet['event']}\ndata: {json.dumps(packet['data'])}\n\n"
        except LumoInferenceUnavailableError as exc:
            err_payload = {
                "status_code": exc.status_code,
                "error": exc.message,
                "request_id": req_id,
            }
            yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"
        except (PermissionError, ValueError) as exc:
            yield f"event: error\ndata: {json.dumps({'status_code': 'INVALID_REQUEST', 'error': str(exc), 'request_id': req_id})}\n\n"
        except Exception as exc:
            logger.exception("chat_stream_unexpected_error request_id=%s", req_id)
            yield (
                f"event: error\ndata: {json.dumps({'status_code': 'INFERENCE_SERVER_UNAVAILABLE', 'error': f'Internal chat stream error: {type(exc).__name__}', 'request_id': req_id})}\n\n"
            )

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Lumo-Request-Id": req_id,
        },
    )


@router.post(
    "/conversations/{conversation_id}/messages/{message_id}/branch",
    dependencies=[Depends(rate_limit(max_requests=30, window_seconds=60, scope="chat_branch"))],
)
async def edit_and_branch_message(
    conversation_id: UUID,
    message_id: UUID,
    payload: MessageEditBranchRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    _quota=Depends(enforce_monthly_token_quota),
    session: AsyncSession = Depends(get_db_session),
) -> StreamingResponse:
    if payload.model_slug:
        _resolve_official_slug_or_400(payload.model_slug)

    req_id = (request.headers.get("X-Correlation-ID") or "").strip() or f"branch-{uuid.uuid4().hex[:12]}"
    service = LumoChatService(session, current_user.tenant_id, current_user.id)

    async def sse_generator() -> AsyncGenerator[str, None]:
        try:
            async for packet in service.branch_from_edited_message(
                conversation_id=conversation_id,
                original_message_id=message_id,
                new_content=payload.new_content,
                temperature=payload.temperature,
                model_slug=payload.model_slug,
                thinking_level=payload.thinking_level,
                max_tokens=payload.max_tokens,
                request_id=req_id,
            ):
                if await request.is_disconnected():
                    lumo_inference_adapter.cancel_request(req_id)
                    break
                yield f"event: {packet['event']}\ndata: {json.dumps(packet['data'])}\n\n"
        except LumoInferenceUnavailableError as exc:
            err_payload = {
                "status_code": exc.status_code,
                "error": exc.message,
                "request_id": req_id,
            }
            yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"
        except (PermissionError, ValueError) as exc:
            yield f"event: error\ndata: {json.dumps({'status_code': 'INVALID_REQUEST', 'error': str(exc), 'request_id': req_id})}\n\n"
        except Exception as exc:
            logger.exception("chat_branch_unexpected_error request_id=%s", req_id)
            yield (
                f"event: error\ndata: {json.dumps({'status_code': 'INFERENCE_SERVER_UNAVAILABLE', 'error': f'Internal branch stream error: {type(exc).__name__}', 'request_id': req_id})}\n\n"
            )

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Lumo-Request-Id": req_id,
        },
    )


@router.post(
    "/conversations/{conversation_id}/share",
    response_model=SharedConversationOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_shared_conversation_link(
    conversation_id: UUID,
    payload: ShareConversationCreate,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> SharedConversationOut:
    service = LumoChatService(session, current_user.tenant_id, current_user.id)
    try:
        shared = await service.create_share_link(conversation_id, payload.expires_in_hours)
        return SharedConversationOut.model_validate(shared)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
