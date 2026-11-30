from __future__ import annotations

import json
from typing import AsyncGenerator, Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.artifacts import artifacts_engine

router = APIRouter(prefix="/artifacts", tags=["Live Interactive Artifacts (Canvas)"])

ArtifactTypeLiteral = Literal["html", "svg", "mermaid", "react"]


class CreateArtifactRequest(BaseModel):
    user_id: str = Field(default="default", max_length=120)
    title: str = Field(..., min_length=1, max_length=120)
    artifact_type: ArtifactTypeLiteral = Field(default="html")
    code: str = Field(..., min_length=1, max_length=120000)
    note: str = Field(default="Initial version", max_length=160)


class UpdateArtifactRequest(BaseModel):
    code: str = Field(..., min_length=1, max_length=120000)
    title: Optional[str] = Field(default=None, max_length=120)
    note: str = Field(default="Updated in Canvas", max_length=160)


class RestoreArtifactRequest(BaseModel):
    version: int = Field(..., ge=1)


class GenerateArtifactRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=6000)
    artifact_type: ArtifactTypeLiteral = Field(default="html")
    existing_code: Optional[str] = Field(default=None, max_length=120000)
    model_slug: str = Field(default="lumo-pro-ultra")


@router.get("")
async def list_artifacts(user_id: Optional[str] = Query(default=None)):
    return {
        "artifacts": artifacts_engine.list_artifacts(user_id=user_id),
        "templates": artifacts_engine.list_templates(),
    }


@router.post("")
async def create_artifact(payload: CreateArtifactRequest):
    rec = artifacts_engine.create_artifact(
        user_id=payload.user_id,
        title=payload.title,
        artifact_type=payload.artifact_type,
        code=payload.code,
        note=payload.note,
    )
    return {"status": "CREATED", "artifact": rec.to_dict(include_preview=True)}


@router.get("/{artifact_id}")
async def get_artifact(artifact_id: str):
    rec = artifacts_engine.get_artifact(artifact_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return {"artifact": rec.to_dict(include_preview=True)}


@router.patch("/{artifact_id}")
async def update_artifact(artifact_id: str, payload: UpdateArtifactRequest):
    rec = artifacts_engine.update_artifact(
        artifact_id=artifact_id,
        code=payload.code,
        title=payload.title,
        note=payload.note,
    )
    if not rec:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return {"status": "UPDATED", "artifact": rec.to_dict(include_preview=True)}


@router.post("/{artifact_id}/restore")
async def restore_artifact_version(artifact_id: str, payload: RestoreArtifactRequest):
    rec = artifacts_engine.restore_version(artifact_id, payload.version)
    if not rec:
        raise HTTPException(status_code=404, detail="Artifact or version not found.")
    return {"status": "RESTORED", "artifact": rec.to_dict(include_preview=True)}


@router.delete("/{artifact_id}")
async def delete_artifact(artifact_id: str):
    if not artifacts_engine.delete_artifact(artifact_id):
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return {"status": "DELETED", "artifact_id": artifact_id}


@router.post("/generate/stream")
async def generate_artifact_stream(payload: GenerateArtifactRequest, request: Request):
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in artifacts_engine.generate_stream(
            prompt=payload.prompt,
            artifact_type=payload.artifact_type,
            existing_code=payload.existing_code,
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
