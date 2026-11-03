from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies.auth import get_current_user
from app.db.session import get_db_session
from app.models.core import User
from app.repositories.vision_voice_repo import VoiceSessionRepository
from app.schemas.vision_voice import (
    SpeechToTextRequest,
    SpeechToTextResponse,
    TextToSpeechRequest,
    VisionAnalyzeRequest,
    VisionAnalyzeResponse,
    VoiceConverseRequest,
    VoiceConverseResponse,
    VoiceSessionOut,
)
from app.services.vision_voice_service import LumoVisionVoiceService

router = APIRouter(tags=["LUMO VISION & VOICE"])

@router.post(
    "/api/v1/vision/analyze",
    response_model=VisionAnalyzeResponse,
    status_code=status.HTTP_200_OK,
)
async def analyze_vision_images(
    payload: VisionAnalyzeRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> VisionAnalyzeResponse:
    service = LumoVisionVoiceService(session, current_user.tenant_id, current_user.id)
    try:
        return await service.analyze_images(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

@router.post(
    "/api/v1/voice/stt",
    response_model=SpeechToTextResponse,
    status_code=status.HTTP_200_OK,
)
async def transcribe_speech_to_text(
    payload: SpeechToTextRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> SpeechToTextResponse:
    service = LumoVisionVoiceService(session, current_user.tenant_id, current_user.id)
    try:
        return await service.transcribe_audio(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

@router.post("/api/v1/voice/tts", status_code=status.HTTP_200_OK)
async def synthesize_text_to_speech_stream(
    payload: TextToSpeechRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> StreamingResponse:
    service = LumoVisionVoiceService(session, current_user.tenant_id, current_user.id)
    return StreamingResponse(
        service.stream_tts_chunks(payload),
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'inline; filename="lumo_tts.wav"',
            "Cache-Control": "no-cache",
        },
    )

@router.post(
    "/api/v1/voice/converse",
    response_model=VoiceConverseResponse,
    status_code=status.HTTP_200_OK,
)
async def voice_to_voice_conversation(
    payload: VoiceConverseRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> VoiceConverseResponse:
    service = LumoVisionVoiceService(session, current_user.tenant_id, current_user.id)
    try:
        return await service.converse_voice_turn(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

@router.get("/api/v1/voice/sessions", response_model=List[VoiceSessionOut])
async def list_user_voice_sessions(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[VoiceSessionOut]:
    repo = VoiceSessionRepository(session, current_user.tenant_id)
    sessions = await repo.list_for_user(current_user.id)
    return [VoiceSessionOut.model_validate(s) for s in sessions]
