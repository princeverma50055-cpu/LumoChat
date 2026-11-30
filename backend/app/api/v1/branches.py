from __future__ import annotations

import json
from typing import AsyncGenerator, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.chat_branching import chat_branching_engine

router = APIRouter(prefix="/branches", tags=["Chat Branching (Tree View)"])


class CreateTreeRequest(BaseModel):
    user_id: str = Field(default="default", max_length=120)
    title: str = Field(default="New Branched Conversation", min_length=1, max_length=140)
    system_prompt: str = Field(
        default="You are LUMO AI, an advanced helpful assistant.", max_length=4000
    )


class ForkNodeRequest(BaseModel):
    node_id: str = Field(..., min_length=2, max_length=80)
    new_content: str = Field(..., min_length=1, max_length=32000)
    branch_label: Optional[str] = Field(default=None, max_length=40)
    model_slug: str = Field(default="lumo-pro")


class SwitchBranchRequest(BaseModel):
    target_node_id: str = Field(..., min_length=2, max_length=80)


class CompareBranchesRequest(BaseModel):
    leaf_a_id: str = Field(..., min_length=2, max_length=80)
    leaf_b_id: str = Field(..., min_length=2, max_length=80)


class StreamBranchReplyRequest(BaseModel):
    parent_node_id: str = Field(..., min_length=2, max_length=80)
    content: str = Field(..., min_length=1, max_length=32000)
    model_slug: str = Field(default="lumo-pro")
    branch_label: Optional[str] = Field(default=None, max_length=40)
    fork_of_node_id: Optional[str] = Field(default=None, max_length=80)


@router.get("/trees")
async def list_trees(user_id: Optional[str] = Query(default=None)):
    items = chat_branching_engine.list_trees(user_id=user_id)
    return {"count": len(items), "trees": items}


@router.post("/trees")
async def create_tree(payload: CreateTreeRequest):
    tree = chat_branching_engine.create_tree(
        user_id=payload.user_id,
        title=payload.title,
        system_prompt=payload.system_prompt,
    )
    return {
        "status": "CREATED",
        "view": chat_branching_engine.serialize_tree_view(tree.id),
    }


@router.get("/trees/{tree_id}")
async def get_tree_view(tree_id: str):
    try:
        return chat_branching_engine.serialize_tree_view(tree_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/trees/{tree_id}")
async def delete_tree(tree_id: str):
    if not chat_branching_engine.delete_tree(tree_id):
        raise HTTPException(status_code=404, detail="Conversation tree not found.")
    return {"status": "DELETED", "tree_id": tree_id}


@router.post("/trees/{tree_id}/fork")
async def fork_tree_node(tree_id: str, payload: ForkNodeRequest):
    try:
        node = chat_branching_engine.fork_from_node(
            tree_id=tree_id,
            node_id=payload.node_id,
            new_content=payload.new_content,
            branch_label=payload.branch_label,
            model_slug=payload.model_slug,
        )
        return {
            "status": "FORKED",
            "node": node.to_dict(),
            "view": chat_branching_engine.serialize_tree_view(tree_id),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/trees/{tree_id}/switch")
async def switch_tree_branch(tree_id: str, payload: SwitchBranchRequest):
    try:
        new_leaf = chat_branching_engine.switch_branch(tree_id, payload.target_node_id)
        return {
            "status": "SWITCHED",
            "active_leaf_id": new_leaf,
            "view": chat_branching_engine.serialize_tree_view(tree_id),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/trees/{tree_id}/compare")
async def compare_tree_branches(tree_id: str, payload: CompareBranchesRequest):
    try:
        return chat_branching_engine.compare_branches(
            tree_id=tree_id,
            leaf_a_id=payload.leaf_a_id,
            leaf_b_id=payload.leaf_b_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/trees/{tree_id}/stream")
async def stream_branch_reply(
    tree_id: str, payload: StreamBranchReplyRequest, request: Request
):
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in chat_branching_engine.stream_branch_reply(
            tree_id=tree_id,
            parent_node_id=payload.parent_node_id,
            user_content=payload.content,
            model_slug=payload.model_slug,
            branch_label=payload.branch_label,
            is_fork_of_node_id=payload.fork_of_node_id,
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
