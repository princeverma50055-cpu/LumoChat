from __future__ import annotations

import json
from typing import AsyncGenerator, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.slash_workflows import slash_workflow_engine

router = APIRouter(prefix="/workflows", tags=["Custom /Slash Workflows"])


class CreateWorkflowRequest(BaseModel):
    command: str = Field(..., min_length=2, max_length=33)
    title: str = Field(..., min_length=2, max_length=100)
    description: str = Field(default="", max_length=260)
    category: str = Field(default="custom", max_length=40)
    system_prompt: str = Field(..., min_length=5, max_length=4000)
    user_template: str = Field(default="{{input}}", min_length=2, max_length=6000)
    second_step_prompt: Optional[str] = Field(default=None, max_length=4000)
    default_model: str = Field(default="lumo-pro")


class ParseWorkflowRequest(BaseModel):
    raw_input: str = Field(..., min_length=2, max_length=16000)


class RunWorkflowRequest(BaseModel):
    raw_input: str = Field(..., min_length=2, max_length=16000)
    model_slug: Optional[str] = Field(default=None)


@router.get("")
async def list_workflows():
    items = slash_workflow_engine.list_workflows()
    return {"count": len(items), "workflows": items}


@router.post("")
async def create_workflow(payload: CreateWorkflowRequest):
    try:
        wf = slash_workflow_engine.create_workflow(
            command=payload.command,
            title=payload.title,
            description=payload.description,
            system_prompt=payload.system_prompt,
            user_template=payload.user_template,
            category=payload.category,
            default_model=payload.default_model,
            second_step_prompt=payload.second_step_prompt,
        )
        return {"status": "CREATED", "workflow": wf.to_dict()}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/{command}")
async def delete_workflow(command: str):
    if not slash_workflow_engine.delete_workflow(command):
        raise HTTPException(
            status_code=400,
            detail="Workflow not found or built-in commands cannot be deleted.",
        )
    return {"status": "DELETED", "command": command}


@router.post("/parse")
async def preview_workflow(payload: ParseWorkflowRequest):
    try:
        return slash_workflow_engine.preview_invocation(payload.raw_input)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/run/stream")
async def run_workflow_stream(payload: RunWorkflowRequest, request: Request):
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in slash_workflow_engine.run_stream(
            raw_input=payload.raw_input,
            model_slug=payload.model_slug,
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
