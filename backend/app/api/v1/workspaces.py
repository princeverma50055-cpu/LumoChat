from __future__ import annotations

import json
from typing import AsyncGenerator, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.workspaces import workspace_engine

router = APIRouter(prefix="/workspaces", tags=["Project Workspaces (RAG Folders)"])


class CreateWorkspaceRequest(BaseModel):
    user_id: str = Field(default="default", max_length=120)
    name: str = Field(..., min_length=2, max_length=100)
    description: str = Field(default="", max_length=300)
    system_instructions: str = Field(default="", max_length=3000)


class AddWorkspaceDocumentRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1, max_length=200000)
    doc_type: str = Field(default="text", max_length=40)


class WorkspaceSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=15)


class WorkspaceAskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000)
    model_slug: str = Field(default="lumo-pro-ultra")
    top_k: int = Field(default=6, ge=1, le=12)


@router.get("")
async def list_workspaces(user_id: Optional[str] = Query(default=None)):
    items = workspace_engine.list_workspaces(user_id=user_id)
    return {"count": len(items), "workspaces": items}


@router.post("")
async def create_workspace(payload: CreateWorkspaceRequest):
    ws = workspace_engine.create_workspace(
        user_id=payload.user_id,
        name=payload.name,
        description=payload.description,
        system_instructions=payload.system_instructions,
    )
    return {"status": "CREATED", "workspace": ws.to_dict()}


@router.delete("/{workspace_id}")
async def delete_workspace(workspace_id: str):
    if not workspace_engine.delete_workspace(workspace_id):
        raise HTTPException(status_code=404, detail="Workspace not found.")
    return {"status": "DELETED", "workspace_id": workspace_id}


@router.post("/{workspace_id}/documents")
async def add_workspace_document(workspace_id: str, payload: AddWorkspaceDocumentRequest):
    try:
        doc = workspace_engine.add_document(
            workspace_id=workspace_id,
            filename=payload.filename,
            content=payload.content,
            doc_type=payload.doc_type,
        )
        ws = workspace_engine.get_workspace(workspace_id)
        return {
            "status": "INGESTED",
            "document": doc.to_dict(),
            "workspace": ws.to_dict() if ws else None,
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/{workspace_id}/documents/{doc_id}")
async def delete_workspace_document(workspace_id: str, doc_id: str):
    if not workspace_engine.delete_document(workspace_id, doc_id):
        raise HTTPException(status_code=404, detail="Document not found in workspace.")
    return {"status": "DELETED", "doc_id": doc_id}


@router.post("/{workspace_id}/search")
async def search_workspace_chunks(workspace_id: str, payload: WorkspaceSearchRequest):
    try:
        chunks = workspace_engine.search_workspace(
            workspace_id=workspace_id,
            query=payload.query,
            top_k=payload.top_k,
        )
        return {"workspace_id": workspace_id, "count": len(chunks), "chunks": chunks}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{workspace_id}/ask/stream")
async def ask_workspace_stream(workspace_id: str, payload: WorkspaceAskRequest, request: Request):
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in workspace_engine.ask_workspace_stream(
            workspace_id=workspace_id,
            question=payload.question,
            model_slug=payload.model_slug,
            top_k=payload.top_k,
            request_id=request_id,
        ):
            if await request.is_disconnected():
                break
            event_name = evt.get("event", "message")
            data_json = json.dumps(evt.get("data", {}), ensure_ascii=False)
            yield f"event: {event_name}\ndata: {data_json}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
