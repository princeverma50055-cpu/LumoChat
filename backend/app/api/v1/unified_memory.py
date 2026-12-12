from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.memory.unified_pgvector_memory import unified_memory_store

router = APIRouter(prefix="/unified-memory", tags=["LUMO Unified pgvector Memory"])


class SaveMemoryRequest(BaseModel):
    content: str = Field(..., min_length=3, max_length=500)
    user_id: str = Field(default="default", max_length=120)
    category: Optional[str] = Field(default=None, max_length=40)
    pinned: bool = Field(default=False)
    conversation_id: Optional[str] = Field(default=None, max_length=120)


class PinMemoryRequest(BaseModel):
    memory_id: str = Field(..., min_length=3, max_length=120)
    pinned: bool
    user_id: str = Field(default="default", max_length=120)


class ConsentRequest(BaseModel):
    user_id: str = Field(default="default", max_length=120)
    memory_enabled: bool


class ForgetCommandRequest(BaseModel):
    command: str = Field(..., min_length=3, max_length=400)
    user_id: str = Field(default="default", max_length=120)


@router.get("/status")
async def memory_status(user_id: str = Query(default="default")) -> Dict[str, Any]:
    enabled = await unified_memory_store.get_consent(user_id)
    items = await unified_memory_store.list_memories(user_id=user_id, limit=100)
    return {
        "ready": True,
        "unified": True,
        "memory_enabled": enabled,
        "total_memories": len(items),
        "storage": unified_memory_store.storage_status(),
    }


@router.get("/list")
async def list_user_memories(
    user_id: str = Query(default="default"),
    q: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> Dict[str, Any]:
    enabled = await unified_memory_store.get_consent(user_id)
    if q and q.strip():
        items = await unified_memory_store.recall_memories(query=q.strip(), user_id=user_id, limit=limit)
    else:
        items = await unified_memory_store.list_memories(user_id=user_id, limit=limit)
    return {
        "user_id": user_id,
        "memory_enabled": enabled,
        "storage": unified_memory_store.storage_status(),
        "memories": [m.to_dict() for m in items],
    }


@router.post("/save")
async def save_user_memory(payload: SaveMemoryRequest) -> Dict[str, Any]:
    res = await unified_memory_store.save_memory(
        content=payload.content,
        user_id=payload.user_id,
        category=payload.category,
        pinned=payload.pinned,
        source_conversation_id=payload.conversation_id,
        enforce_consent=True,
    )
    if not res.get("saved") and res.get("rejected_reason") == "PII_OR_SECRET_BLOCKED":
        raise HTTPException(status_code=422, detail=res.get("detail", "Private PII/secrets cannot be stored."))
    return res


@router.post("/forget-command")
async def forget_command_endpoint(payload: ForgetCommandRequest) -> Dict[str, Any]:
    matched, deleted = await unified_memory_store.forget_by_command(
        payload.command, user_id=payload.user_id
    )
    return {"command_detected": matched, "deleted_count": len(deleted), "deleted": deleted}


@router.patch("/pin")
async def pin_user_memory(payload: PinMemoryRequest) -> Dict[str, Any]:
    ok = await unified_memory_store.set_pinned(
        payload.memory_id, payload.pinned, user_id=payload.user_id
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"updated": True, "memory_id": payload.memory_id, "pinned": payload.pinned}


@router.post("/consent")
async def update_memory_consent(payload: ConsentRequest) -> Dict[str, Any]:
    val = await unified_memory_store.set_consent(payload.user_id, payload.memory_enabled)
    return {"user_id": payload.user_id, "memory_enabled": val}


@router.delete("/{memory_id}")
async def delete_user_memory(
    memory_id: str,
    user_id: str = Query(default="default"),
) -> Dict[str, Any]:
    ok = await unified_memory_store.delete_memory(memory_id, user_id=user_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"deleted": True, "memory_id": memory_id}
