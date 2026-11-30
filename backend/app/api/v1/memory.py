from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.ai.long_term_memory import long_term_memory

router = APIRouter(prefix="/memory", tags=["Long-Term Memory"])

CategoryLiteral = Literal["preference", "project", "fact", "instruction", "style"]


class CreateMemoryRequest(BaseModel):
    user_id: str = Field(default="default", max_length=120)
    content: str = Field(..., min_length=3, max_length=1000)
    category: CategoryLiteral = Field(default="fact")
    importance: float = Field(default=0.75, ge=0.1, le=1.0)
    pinned: bool = Field(default=False)


class UpdateMemoryRequest(BaseModel):
    user_id: str = Field(default="default", max_length=120)
    content: Optional[str] = Field(default=None, min_length=3, max_length=1000)
    category: Optional[CategoryLiteral] = None
    importance: Optional[float] = Field(default=None, ge=0.1, le=1.0)
    pinned: Optional[bool] = None


class RecallMemoryRequest(BaseModel):
    user_id: str = Field(default="default", max_length=120)
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)
    category: Optional[CategoryLiteral] = None


class ExtractMemoryRequest(BaseModel):
    user_id: str = Field(default="default", max_length=120)
    text: str = Field(..., min_length=6, max_length=6000)
    model_slug: str = Field(default="lumo-lite")


@router.get("/items")
async def list_memory_items(
    user_id: str = Query(default="default"),
    category: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
):
    items = long_term_memory.list_memories(user_id=user_id, category=category, query=q)
    return {"count": len(items), "items": items}


@router.post("/items")
async def create_memory_item(payload: CreateMemoryRequest):
    rec = long_term_memory.add_memory(
        user_id=payload.user_id,
        content=payload.content,
        category=payload.category,
        importance=payload.importance,
        pinned=payload.pinned,
    )
    return {"status": "SAVED", "item": rec.to_public_dict()}


@router.patch("/items/{memory_id}")
async def update_memory_item(memory_id: str, payload: UpdateMemoryRequest):
    rec = long_term_memory.update_memory(
        user_id=payload.user_id,
        memory_id=memory_id,
        content=payload.content,
        category=payload.category,
        importance=payload.importance,
        pinned=payload.pinned,
    )
    if not rec:
        raise HTTPException(status_code=404, detail="Memory item not found.")
    return {"status": "UPDATED", "item": rec.to_public_dict()}


@router.delete("/items/{memory_id}")
async def delete_memory_item(memory_id: str, user_id: str = Query(default="default")):
    if not long_term_memory.delete_memory(user_id=user_id, memory_id=memory_id):
        raise HTTPException(status_code=404, detail="Memory item not found.")
    return {"status": "DELETED", "memory_id": memory_id}


@router.post("/recall")
async def recall_memories(payload: RecallMemoryRequest):
    items = long_term_memory.recall(
        user_id=payload.user_id,
        query=payload.query,
        top_k=payload.top_k,
        category=payload.category,
    )
    prompt_block = long_term_memory.build_memory_prompt_block(
        user_id=payload.user_id,
        query=payload.query,
        top_k=payload.top_k,
    )
    return {"count": len(items), "items": items, "prompt_block": prompt_block}


@router.post("/extract")
async def extract_memories(payload: ExtractMemoryRequest):
    return await long_term_memory.extract_from_text(
        user_id=payload.user_id,
        text=payload.text,
        model_slug=payload.model_slug,
    )
