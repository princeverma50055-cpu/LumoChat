from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from app.ai.client import ai_client, redact_secrets
from app.ai.file_generator import universal_file_generator
from app.ai.file_pipeline import stream_file_generation
from app.api.dependencies.rate_limit import rate_limit

router = APIRouter(prefix="/files", tags=["Universal Chat File Generator"])

SSE_HEARTBEAT_INTERVAL_SEC = 10.0
_STREAM_END = object()


class FileGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=24000)
    format: str = Field(default="pdf", max_length=24)
    title: Optional[str] = Field(default=None, max_length=160)
    use_research: Optional[bool] = Field(default=None)
    model_slug: str = Field(default="lumo-pro", max_length=64)
    history: List[Dict[str, str]] = Field(default_factory=list, max_length=12)




class FileCompileRequest(BaseModel):
    title: str = Field(default="LUMO AI Document", max_length=160)
    content: str = Field(..., min_length=1, max_length=120000)
    format: str = Field(default="pdf", max_length=24)
    sources: List[Dict[str, str]] = Field(default_factory=list, max_length=20)


@router.post("/compile", status_code=status.HTTP_200_OK)
async def compile_existing_content(payload: FileCompileRequest) -> dict:
    try:
        artifact = await asyncio.to_thread(
            universal_file_generator.build_file,
            payload.title,
            payload.content,
            payload.format,
            payload.sources,
        )
        artifact["title"] = payload.title
        return artifact
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Compile failed: {exc}") from exc


@router.get("/status")
async def files_status() -> dict:
    return universal_file_generator.list_capabilities()


@router.get("/{file_id}/download")
async def download_generated_file(file_id: str) -> Response:
    record = universal_file_generator.get_file(file_id.strip())
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Generated file expired or not found. Please regenerate it in chat.",
        )
    return Response(
        content=record.raw_bytes,
        media_type=record.mime_type,
        headers={
            "Content-Disposition": f'attachment; filename="{record.filename}"',
            "Cache-Control": "no-store",
            "X-Lumo-File-Id": record.file_id,
        },
    )


@router.post(
    "/generate/stream",
    dependencies=[Depends(rate_limit(max_requests=25, window_seconds=60, scope="files_generate"))],
)
async def generate_file_stream(payload: FileGenerateRequest, request: Request):
    request_id = (request.headers.get("X-Correlation-ID") or "").strip() or f"fgen-{uuid.uuid4().hex[:10]}"

    async def event_generator() -> AsyncGenerator[str, None]:
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=128)

        async def _producer() -> None:
            try:
                async for evt in stream_file_generation(
                    prompt=payload.prompt, file_format=payload.format, title=payload.title,
                    use_research=payload.use_research, model_slug=payload.model_slug,
                    history=payload.history, request_id=request_id,
                ):
                    await queue.put(evt)
            except asyncio.CancelledError:
                ai_client.cancel_request(request_id)
                raise
            except Exception as exc:
                await queue.put({"event": "error", "data": {"error": redact_secrets(str(exc), [ai_client._get_nvidia_api_key()])}})
            finally:
                await queue.put(_STREAM_END)

        task = asyncio.create_task(_producer())
        try:
            while True:
                if await request.is_disconnected():
                    ai_client.cancel_request(request_id)
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=SSE_HEARTBEAT_INTERVAL_SEC)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                    continue
                if item is _STREAM_END:
                    break
                yield f"event: {item.get('event', 'message')}\ndata: {json.dumps(item.get('data', {}), ensure_ascii=False)}\n\n"
        finally:
            if not task.done():
                ai_client.cancel_request(request_id)
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "Connection": "keep-alive", "X-Accel-Buffering": "no", "X-Lumo-Request-Id": request_id},
    )
