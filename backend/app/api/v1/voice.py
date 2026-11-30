from __future__ import annotations

import json
from typing import AsyncGenerator, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.voice_mode import voice_engine

router = APIRouter(prefix="/voice", tags=["Real-Time Voice Mode"])

LanguageLiteral = Literal["auto", "en", "hi", "hinglish"]


class TranscribeRequest(BaseModel):
    audio_base64: str = Field(..., min_length=32)
    mime_type: str = Field(default="audio/webm", max_length=64)
    language: LanguageLiteral = Field(default="auto")


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    persona_id: str = Field(default="kabir-hinglish", max_length=64)
    speed: float = Field(default=1.0, ge=0.7, le=1.4)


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
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/turn/stream")
async def stream_voice_turn(payload: VoiceTurnRequest, request: Request):
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in voice_engine.stream_voice_turn(
            transcript=payload.transcript,
            history=payload.history,
            persona_id=payload.persona_id,
            language=payload.language,
            model_slug=payload.model_slug,
            speed=payload.speed,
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
