from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, AsyncGenerator, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.client import ai_client, redact_secrets
from app.ai.voice_mode import voice_engine

router = APIRouter(prefix="/voice", tags=["Real-Time Voice Mode"])

LanguageLiteral = Literal["auto", "en", "hi", "hinglish"]
SSE_HEARTBEAT_INTERVAL_SEC = 10.0
_STREAM_END = object()


class TranscribeRequest(BaseModel):
    audio_base64: str = Field(..., min_length=32)
    mime_type: str = Field(default="audio/webm", max_length=64)
    language: LanguageLiteral = Field(default="auto")


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    persona_id: str = Field(default="kabir-hinglish", max_length=64)
    speed: float = Field(default=1.0, ge=0.7, le=1.4)
    language: LanguageLiteral = Field(default="auto")


class VoiceTurnRequest(BaseModel):
    transcript: str = Field(..., min_length=1, max_length=4000)
    history: Optional[List[Dict[str, str]]] = Field(default=None, max_length=16)
    persona_id: str = Field(default="kabir-hinglish", max_length=64)
    language: LanguageLiteral = Field(default="hinglish")
    model_slug: str = Field(default="lumo-pro")
    speed: float = Field(default=1.0, ge=0.7, le=1.4)


@router.get("/status")
async def voice_status():
    return voice_engine.get_readiness()


@router.post("/transcribe")
async def transcribe_voice(payload: TranscribeRequest):
    try:
        return await voice_engine.transcribe_audio(
            audio_base64=payload.audio_base64,
            mime_type=payload.mime_type,
            language=payload.language,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/synthesize")
async def synthesize_voice(payload: SynthesizeRequest):
    try:
        return await voice_engine.synthesize_speech(
            text=payload.text,
            persona_id=payload.persona_id,
            speed=payload.speed,
            language=payload.language,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/turn/stream")
async def stream_voice_turn(payload: VoiceTurnRequest, request: Request):
    request_id = (
        (request.headers.get("X-Correlation-ID") or "").strip()
        or f"voice-{uuid.uuid4().hex[:10]}"
    )

    async def event_generator() -> AsyncGenerator[str, None]:
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=128)

        async def _producer() -> None:
            try:
                async for evt in voice_engine.stream_voice_turn(
                    transcript=payload.transcript,
                    history=payload.history,
                    persona_id=payload.persona_id,
                    language=payload.language,
                    model_slug=payload.model_slug,
                    speed=payload.speed,
                    request_id=request_id,
                ):
                    await queue.put(evt)
            except asyncio.CancelledError:
                ai_client.cancel_request(request_id)
                raise
            except Exception as exc:
                safe_msg = redact_secrets(str(exc), [ai_client._get_nvidia_api_key()])
                await queue.put({"event": "error", "data": {"error": safe_msg}})
            finally:
                await queue.put(_STREAM_END)

        producer_task = asyncio.create_task(_producer())
        try:
            while True:
                if await request.is_disconnected():
                    ai_client.cancel_request(request_id)
                    break

                try:
                    item = await asyncio.wait_for(
                        queue.get(), timeout=SSE_HEARTBEAT_INTERVAL_SEC
                    )
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        ai_client.cancel_request(request_id)
                        break
                    yield ": ping\n\n"
                    continue

                if item is _STREAM_END:
                    break

                event_name = item.get("event", "message")
                data_json = json.dumps(item.get("data", {}), ensure_ascii=False)
                yield f"event: {event_name}\ndata: {data_json}\n\n"
        finally:
            if not producer_task.done():
                ai_client.cancel_request(request_id)
                producer_task.cancel()
                try:
                    await producer_task
                except (asyncio.CancelledError, Exception):
                    pass

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Lumo-Request-Id": request_id,
        },
    )
