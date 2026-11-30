from __future__ import annotations

import json
from typing import AsyncGenerator, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.data_analyst import CleanStrategy, data_analyst_engine

router = APIRouter(prefix="/data-analyst", tags=["Data Analyst Mode"])


class IngestDatasetRequest(BaseModel):
    user_id: str = Field(default="default", max_length=120)
    name: str = Field(..., min_length=1, max_length=120)
    source_format: Literal["csv", "tsv", "json", "xlsx"] = Field(default="csv")
    content: str = Field(..., min_length=2, max_length=16_000_000)


class CleanDatasetRequest(BaseModel):
    operations: List[CleanStrategy] = Field(..., min_length=1, max_length=5)


class RunPythonRequest(BaseModel):
    code: str = Field(..., min_length=2, max_length=8000)


class AskDatasetRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000)
    model_slug: str = Field(default="lumo-pro-ultra")


@router.get("/datasets")
async def list_datasets(user_id: Optional[str] = Query(default=None)):
    items = data_analyst_engine.list_datasets(user_id=user_id)
    return {"count": len(items), "datasets": items}


@router.get("/datasets/{dataset_id}")
async def get_dataset_detail(dataset_id: str):
    rec = data_analyst_engine.get_dataset(dataset_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return {"dataset": rec.to_full_dict()}


@router.post("/ingest")
async def ingest_dataset(payload: IngestDatasetRequest):
    try:
        rec = data_analyst_engine.ingest_dataset(
            user_id=payload.user_id,
            name=payload.name,
            source_format=payload.source_format,
            content=payload.content,
        )
        return {"status": "INGESTED", "dataset": rec.to_full_dict()}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/sample")
async def load_sample_dataset(user_id: str = Query(default="default")):
    rec = data_analyst_engine.load_sample_dataset(user_id=user_id)
    return {"status": "LOADED", "dataset": rec.to_full_dict()}


@router.post("/datasets/{dataset_id}/clean")
async def clean_dataset(dataset_id: str, payload: CleanDatasetRequest):
    try:
        rec = data_analyst_engine.clean_dataset(dataset_id, payload.operations)
        return {"status": "CLEANED", "dataset": rec.to_full_dict()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/run-python")
async def run_python_on_dataset(dataset_id: str, payload: RunPythonRequest):
    try:
        return data_analyst_engine.run_python(dataset_id, payload.code)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Runtime error: {exc}") from exc


@router.post("/datasets/{dataset_id}/ask/stream")
async def ask_dataset_stream(dataset_id: str, payload: AskDatasetRequest, request: Request):
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in data_analyst_engine.ask_dataset_stream(
            dataset_id=dataset_id,
            question=payload.question,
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


@router.delete("/datasets/{dataset_id}")
async def delete_dataset(dataset_id: str):
    if not data_analyst_engine.delete_dataset(dataset_id):
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return {"status": "DELETED", "dataset_id": dataset_id}
