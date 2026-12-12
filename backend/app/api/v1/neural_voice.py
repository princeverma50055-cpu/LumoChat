from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.voice.neural_voice import (
    get_voice_status,
    split_sentences_for_queue,
    synthesize_neural_mp3,
    transcribe_whisper_audio,
)

router = APIRouter(prefix="/neural-voice", tags=["LUMO Neural Voice & Living Orb"])


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1500)
    voice_id: str = Field(default="hinglish_male", max_length=60)
    speed: float = Field(default=1.0, ge=0.7, le=1.35)


class SplitSentencesRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=32_000)


@router.get("/status")
async def neural_voice_status() -> Dict[str, Any]:
    return get_voice_status()


@router.post("/split-sentences")
async def split_sentences_endpoint(payload: SplitSentencesRequest) -> Dict[str, Any]:
    sentences = split_sentences_for_queue(payload.text)
    return {"count": len(sentences), "sentences": sentences}


@router.post("/tts")
async def neural_tts_endpoint(payload: TtsRequest) -> Response:
    audio_bytes, meta = await synthesize_neural_mp3(
        text=payload.text,
        voice_id=payload.voice_id,
        speed=payload.speed,
    )
    if audio_bytes is None:
        code = 503 if meta.get("status") in ("NOT_CONFIGURED", "TTS_UNREACHABLE") else 502
        raise HTTPException(status_code=code, detail=meta)
    return Response(
        content=audio_bytes,
        media_type=meta.get("content_type", "audio/mpeg"),
        headers={"Cache-Control": "no-store", "X-Lumo-Voice-Id": str(meta.get("voice_id", ""))},
    )


@router.post("/stt")
async def neural_stt_endpoint(request: Request) -> Dict[str, Any]:
    raw_bytes = await request.body()
    ct = request.headers.get("content-type") or "audio/webm"
    fname = request.headers.get("x-audio-filename") or "speech.webm"
    lang = request.headers.get("x-audio-language") or "hi"

    res = await transcribe_whisper_audio(
        audio_bytes=raw_bytes,
        filename=fname,
        content_type=ct,
        language=lang,
    )
    if not res.get("ok") and res.get("status") == "NOT_CONFIGURED":
        raise HTTPException(status_code=503, detail=res)
    return res
