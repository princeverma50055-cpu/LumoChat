from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, field_validator

# --- LUMO VISION Schemas ---
SupportedImageMime = Literal["image/jpeg", "image/png", "image/webp"]

class VisionImageInput(BaseModel):
    mime_type: SupportedImageMime = Field(default="image/jpeg")
    image_base64: str = Field(..., min_length=16, description="Base64-encoded image bytes without data URI prefix")
    file_name: str = Field(default="upload.jpg", max_length=255)

    @field_validator("image_base64")
    @classmethod
    def strip_data_uri_prefix(cls, v: str) -> str:
        if "," in v and v.strip().startswith("data:"):
            return v.split(",", 1)[1].strip()
        return v.strip()

class VisionAnalyzeRequest(BaseModel):
    prompt: str = Field(
        default="Analyze this image thoroughly, including any visible text, diagrams, or objects.",
        min_length=1,
        max_length=8000,
    )
    images: List[VisionImageInput] = Field(..., min_length=1, max_length=4)
    conversation_id: Optional[UUID] = None
    model_slug: str = Field(default="lumo-vision-7b")
    extract_ocr_structured: bool = Field(default=False)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1536, ge=1, le=8192)

class VisionAnalyzeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    analysis: str
    model_slug: str
    image_count: int
    attachment_ids: List[UUID] = Field(default_factory=list)
    latency_ms: int

# --- LUMO VOICE Schemas ---
STTModelSlug = Literal["whisper-large-v3", "whisper-distil-large-v3"]
TTSVoiceSlug = Literal["lumo-aura", "lumo-deep", "lumo-bright", "lumo-calm"]

class SpeechToTextRequest(BaseModel):
    audio_base64: str = Field(..., min_length=16, description="Base64-encoded WAV/WEBM/MP3 audio payload")
    language: str = Field(default="en", min_length=2, max_length=10)
    stt_model: STTModelSlug = Field(default="whisper-large-v3")
    tts_voice: TTSVoiceSlug = Field(default="lumo-aura")
    prompt_hint: Optional[str] = Field(default=None, max_length=500)

    @field_validator("audio_base64")
    @classmethod
    def strip_audio_data_uri(cls, v: str) -> str:
        if "," in v and v.strip().startswith("data:"):
            return v.split(",", 1)[1].strip()
        return v.strip()

class SpeechToTextResponse(BaseModel):
    session_id: UUID
    transcript: str
    language: str
    stt_model: str
    duration_seconds: int
    confidence: float = Field(default=0.98, ge=0.0, le=1.0)
    latency_ms: int

class TextToSpeechRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4096)
    voice: TTSVoiceSlug = Field(default="lumo-aura")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    sample_rate: int = Field(default=24000)

class VoiceConverseRequest(BaseModel):
    audio_base64: str = Field(..., min_length=16)
    language: str = Field(default="en")
    stt_model: STTModelSlug = Field(default="whisper-large-v3")
    tts_voice: TTSVoiceSlug = Field(default="lumo-aura")
    llm_model_slug: str = Field(default="lumo-7b-instruct")

class VoiceConverseResponse(BaseModel):
    session_id: UUID
    user_transcript: str
    assistant_reply: str
    audio_wav_base64: str
    duration_seconds: int
    latency_ms: int

class VoiceSessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    user_id: UUID
    stt_model: str
    tts_voice: str
    duration_seconds: int
    created_at: datetime
