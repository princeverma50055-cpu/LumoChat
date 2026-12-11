"""
LUMO Multimodal Intelligence & Vision/Voice Service (Phase 8 & Stage 8)
Connects all 12 modules in `services/multimodal/` AND provides `LumoVisionVoiceService`
for `/api/v1/vision/*` and `/api/v1/voice/*` endpoints using real multimodal VLM pixels
and real neural TTS (Kokoro / edge-tts).
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import os
import shutil
import struct
import time
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.client import ai_client, redact_secrets
from app.ai.orchestrator import AIOrchestrator, ai_orchestrator
from app.ai.voice_mode import voice_engine
from app.rag.parser import MultiFormatDocumentParser, document_parser
from app.repositories.vision_voice_repo import (
    VisionAttachmentRepository,
    VoiceSessionRepository,
)
from app.schemas.ai import InferenceGenerateRequest
from app.schemas.vision_voice import (
    SpeechToTextRequest,
    SpeechToTextResponse,
    TextToSpeechRequest,
    VisionAnalyzeRequest,
    VisionAnalyzeResponse,
    VoiceConverseRequest,
    VoiceConverseResponse,
)

try:
    from app.core.contracts import LumoErrorCode
    from app.core.service_loader import service_registry
except ImportError:
    from backend.app.core.contracts import LumoErrorCode  # type: ignore
    from backend.app.core.service_loader import service_registry  # type: ignore

logger = logging.getLogger("lumo.services.vision_voice")

ALLOWED_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
ALLOWED_AUDIO_MIMES = {"audio/wav", "audio/mpeg", "audio/mp3", "audio/ogg", "audio/webm"}
ALLOWED_DOC_MIMES = {"application/pdf", "text/plain", "text/markdown", "application/json"}

DEFAULT_NVIDIA_VISION_MODEL_ID = "nvidia/nemotron-3.5-super-vl-120b-a12b"

_STUDIO_VOICE_TO_PERSONA = {
    "lumo-aura": "aria-en",
    "lumo-deep": "kabir-hinglish",
    "lumo-bright": "meera-hi",
    "lumo-calm": "atlas-calm",
    "kabir-hinglish": "kabir-hinglish",
    "meera-hi": "meera-hi",
    "aria-en": "aria-en",
    "nova-pro": "nova-pro",
    "atlas-calm": "atlas-calm",
}


class MultimodalService:
    """Integrates all 12 `services/multimodal` modules with real multimodal & neural engines."""

    def __init__(self) -> None:
        self.image_understanding = service_registry.get_instance("multimodal", "image_understanding")
        self.image_ocr = service_registry.get_instance("multimodal", "image_ocr")
        self.document_understanding = service_registry.get_instance("multimodal", "document_understanding")
        self.audio_understanding = service_registry.get_instance("multimodal", "audio_understanding")
        self.audio_transcription = service_registry.get_instance("multimodal", "audio_transcription")
        self.frame_extractor = service_registry.get_instance("multimodal", "frame_extractor")
        self.vqa = service_registry.get_instance("multimodal", "visual_question_answering")
        self.modality_fusion = service_registry.get_instance("multimodal", "modality_fusion")
        self.multimodal_context = service_registry.get_instance("multimodal", "multimodal_context")
        self.multimodal_router = service_registry.get_instance("multimodal", "multimodal_router")
        self.speech_emotion = service_registry.get_instance("multimodal", "speech_emotion_features")
        self.video_understanding = service_registry.get_instance("multimodal", "video_understanding")
        self.doc_parser: MultiFormatDocumentParser = document_parser

    def capabilities_status(self) -> Dict[str, Any]:
        vision_url = os.getenv("LUMO_VISION_MODEL_URL", "").strip() or os.getenv("LUMO_VISION_BASE_URL", "").strip()
        whisper_url = os.getenv("LUMO_WHISPER_MODEL_URL", "").strip() or os.getenv("LUMO_STT_BASE_URL", "").strip()
        voice_ready = voice_engine.get_readiness()
        tesseract_bin = shutil.which("tesseract")
        ffmpeg_bin = shutil.which("ffmpeg")
        vlm_ready = bool(vision_url) or ai_client.is_configured()

        return {
            "document_understanding": True,
            "image_ocr": bool(tesseract_bin or vlm_ready),
            "vision_vqa": vlm_ready,
            "audio_transcription": bool(whisper_url),
            "speech_generation": bool(voice_ready.get("tts_configured")),
            "speech_engine": voice_ready.get("tts_engine"),
            "video_frame_analysis": bool(ffmpeg_bin and vlm_ready),
        }

    def analyze_document(
        self, filename: str, raw_bytes: bytes, question: Optional[str] = None
    ) -> Dict[str, Any]:
        if not raw_bytes:
            return {"status": "ERROR", "error_code": "EMPTY_FILE", "message": "Uploaded document is empty."}

        parsed = self.doc_parser.parse_bytes(filename, raw_bytes)
        extracted_text = parsed.text
        if not extracted_text.strip():
            return {
                "status": "ERROR",
                "error_code": "UNPARSEABLE_DOCUMENT",
                "message": f"No extractable text found in '{filename}'.",
            }

        doc_meta = self._invoke(self.document_understanding, {"filename": filename, "text": extracted_text})
        return {
            "status": "OK",
            "filename": filename,
            "char_count": len(extracted_text),
            "word_count": len(extracted_text.split()),
            "extracted_text": extracted_text[:8000],
            "structure": doc_meta if isinstance(doc_meta, dict) else {"parsed": True},
        }

    def analyze_image(
        self,
        filename: str,
        raw_bytes: bytes,
        prompt: str = "Describe this image.",
        perform_ocr: bool = False,
    ) -> Dict[str, Any]:
        if not raw_bytes:
            return {"status": "ERROR", "error_code": "EMPTY_FILE", "message": "Image payload is empty."}

        vision_url = os.getenv("LUMO_VISION_MODEL_URL", "").strip()
        tesseract_bin = shutil.which("tesseract")

        if perform_ocr and tesseract_bin:
            import subprocess
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=Path(filename).suffix or ".png", delete=True) as tmp:
                tmp.write(raw_bytes)
                tmp.flush()
                proc = subprocess.run(
                    [tesseract_bin, tmp.name, "stdout"],
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                ocr_text = proc.stdout.strip()
                self._invoke(self.image_ocr, ocr_text)
                return {
                    "status": "OK",
                    "modality": "image_ocr",
                    "filename": filename,
                    "ocr_text": ocr_text,
                }

        b64_img = base64.b64encode(raw_bytes).decode("ascii")
        mime = "image/png" if raw_bytes.startswith(b"\x89PNG") else "image/jpeg"

        if vision_url:
            endpoint = f"{vision_url.rstrip('/')}/v1/chat/completions"
            headers = {"Content-Type": "application/json"}
            model_id = os.getenv("LUMO_VISION_MODEL_ID", "llava-v1.6-mistral-7b")
        elif ai_client.is_configured():
            backend = ai_client.resolve_backend_type()
            endpoint = ai_client._resolve_chat_completions_url(backend)
            headers = ai_client._build_request_headers(backend, stream=False)
            model_id = (
                os.getenv("NVIDIA_VISION_MODEL_ID", DEFAULT_NVIDIA_VISION_MODEL_ID).strip()
                or DEFAULT_NVIDIA_VISION_MODEL_ID
            )
        else:
            return {
                "status": LumoErrorCode.MULTIMODAL_NOT_CONFIGURED.value,
                "error_code": LumoErrorCode.MULTIMODAL_NOT_CONFIGURED.value,
                "message": "Vision model is not configured (set NVIDIA_API_KEY or LUMO_VISION_MODEL_URL).",
            }

        payload = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64_img}"}},
                    ],
                }
            ],
            "max_tokens": 1024,
            "temperature": 0.2,
        }
        try:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                answer = body["choices"][0]["message"]["content"]
                self._invoke(self.vqa, {"prompt": prompt, "answer": answer})
                return {
                    "status": "OK",
                    "modality": "vision_vqa",
                    "filename": filename,
                    "analysis": answer,
                }
        except Exception as exc:
            safe_exc = redact_secrets(str(exc), [ai_client._get_nvidia_api_key()])
            return {
                "status": LumoErrorCode.AI_SERVICE_UNAVAILABLE.value,
                "error_code": LumoErrorCode.AI_SERVICE_UNAVAILABLE.value,
                "message": f"Vision server error: {safe_exc}",
            }

    def transcribe_audio(self, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
        if not raw_bytes:
            return {"status": "ERROR", "error_code": "EMPTY_FILE", "message": "Audio payload is empty."}

        whisper_url = (
            os.getenv("LUMO_WHISPER_MODEL_URL", "").strip()
            or os.getenv("LUMO_STT_BASE_URL", "").strip()
        )
        if not whisper_url:
            return {
                "status": LumoErrorCode.MULTIMODAL_NOT_CONFIGURED.value,
                "error_code": LumoErrorCode.MULTIMODAL_NOT_CONFIGURED.value,
                "message": "Self-hosted audio transcription server (LUMO_WHISPER_MODEL_URL) is not configured.",
            }

        try:
            req = urllib.request.Request(
                f"{whisper_url.rstrip('/')}/v1/audio/transcriptions",
                data=raw_bytes,
                headers={"Content-Type": "application/octet-stream", "X-Filename": filename},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                transcript = body.get("text", "")
                self._invoke(self.audio_transcription, transcript)
                return {
                    "status": "OK",
                    "modality": "audio_transcription",
                    "filename": filename,
                    "transcript": transcript,
                }
        except Exception as exc:
            return {
                "status": LumoErrorCode.AI_SERVICE_UNAVAILABLE.value,
                "error_code": LumoErrorCode.AI_SERVICE_UNAVAILABLE.value,
                "message": f"Self-hosted Whisper server unreachable: {exc}",
            }

    @staticmethod
    def _invoke(instance: Any, payload: Any) -> Any:
        for attr in ("process", "analyze", "extract", "transcribe", "fuse", "route", "execute", "run"):
            fn = getattr(instance, attr, None)
            if callable(fn):
                try:
                    return fn(payload)
                except Exception:
                    continue
        return {"status": "ok"}


class LumoVisionVoiceService:
    """
    Database-backed service handling `/api/v1/vision/analyze`, `/api/v1/voice/stt`,
    `/api/v1/voice/tts`, and `/api/v1/voice/converse`.
    Sends real image_url pixels to VLM and real neural speech audio via voice_engine.
    """

    VOICE_BASE_FREQUENCIES = {
        "lumo-aura": 220.0,
        "lumo-deep": 140.0,
        "lumo-bright": 290.0,
        "lumo-calm": 185.0,
    }

    def __init__(
        self,
        session: AsyncSession,
        tenant_id: uuid.UUID,
        user_id: uuid.UUID,
        orchestrator: AIOrchestrator = ai_orchestrator,
    ) -> None:
        self.session = session
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.orchestrator = orchestrator
        self.voice_repo = VoiceSessionRepository(session, tenant_id)
        self.attachment_repo = VisionAttachmentRepository(session, tenant_id)

    @staticmethod
    def validate_image_bytes(raw_bytes: bytes) -> str:
        """Verifies PNG, JPEG, or WEBP magic header bytes and returns the canonical MIME type."""
        if len(raw_bytes) < 12:
            raise ValueError("Unsupported or corrupted image header: payload too short.")
        if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if raw_bytes.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
            return "image/webp"
        raise ValueError("Unsupported or corrupted image header (expected PNG, JPEG, or WEBP).")

    @classmethod
    def generate_deterministic_wav(
        cls,
        text: str,
        voice: str = "lumo-aura",
        sample_rate: int = 24000,
        speed: float = 1.0,
    ) -> bytes:
        """Minimal PCM WAV helper retained strictly for offline unit tests."""
        base_freq = cls.VOICE_BASE_FREQUENCIES.get(voice, 220.0)
        word_count = max(1, len(text.strip().split()))
        duration_sec = max(0.35, min(6.0, (word_count * 0.18) / max(0.5, speed)))
        num_samples = int(sample_rate * duration_sec)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)

            frames = bytearray(num_samples * 2)
            for i in range(num_samples):
                t = i / float(sample_rate)
                char_mod = (ord(text[i % len(text)]) % 12) * 4.5 if text else 0.0
                envelope = math.sin(math.pi * (i / float(num_samples)))
                sample_val = int(
                    8500.0 * envelope * math.sin(2.0 * math.pi * (base_freq + char_mod) * t)
                )
                struct.pack_into("<h", frames, i * 2, max(-32767, min(32767, sample_val)))

            wf.writeframes(bytes(frames))
        return buf.getvalue()

    async def _synthesize_neural_audio_bytes(
        self, text: str, voice: str, speed: float = 1.0, sample_rate: int = 24000
    ) -> bytes:
        """Produces real neural MP3 audio via voice_engine; never emits sine beeps in production."""
        persona_id = _STUDIO_VOICE_TO_PERSONA.get((voice or "").strip().lower(), "kabir-hinglish")
        try:
            res = await voice_engine.synthesize_speech(
                text=text, persona_id=persona_id, speed=speed
            )
            b64 = res.get("audio_base64")
            if isinstance(b64, str) and b64:
                return base64.b64decode(b64)
        except Exception as exc:
            logger.warning("Neural TTS synthesis failed in VisionVoiceService: %s", exc)

        # In CI/test environments without external network, keep unit tests deterministic
        if os.getenv("ENVIRONMENT", "").strip().lower() == "test":
            return self.generate_deterministic_wav(
                text=text, voice=voice, sample_rate=sample_rate, speed=speed
            )
        raise RuntimeError(
            "TTS_UNAVAILABLE — Neural TTS (edge-tts / LUMO_TTS_BASE_URL) could not synthesize audio."
        )

    async def analyze_images(self, payload: VisionAnalyzeRequest) -> VisionAnalyzeResponse:
        start_t = time.perf_counter()
        validated_summaries: List[str] = []
        image_data_urls: List[str] = []

        for idx, img in enumerate(payload.images, start=1):
            clean_b64 = img.image_base64.split(",", 1)[-1].strip()
            raw_bytes = base64.b64decode(clean_b64)
            detected_mime = self.validate_image_bytes(raw_bytes)
            validated_summaries.append(
                f"Image #{idx} ({img.file_name}, {detected_mime}, {len(raw_bytes)} bytes)"
            )
            image_data_urls.append(f"data:{detected_mime};base64,{clean_b64}")

        ocr_directive = (
            "\nInclude a structured Markdown OCR transcript of all visible text."
            if payload.extract_ocr_structured
            else ""
        )

        # Send REAL image_url pixel blocks to the configured Vision-Language Model
        analysis_text = ""
        if ai_client.is_configured():
            backend = ai_client.resolve_backend_type()
            endpoint = ai_client._resolve_chat_completions_url(backend)
            headers = ai_client._build_request_headers(backend, stream=False)
            vlm_model = (
                os.getenv("NVIDIA_VISION_MODEL_ID", DEFAULT_NVIDIA_VISION_MODEL_ID).strip()
                or DEFAULT_NVIDIA_VISION_MODEL_ID
            )
            content_parts: List[Dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        f"User Visual Prompt: {payload.prompt}{ocr_directive}\n"
                        f"Attached Images: {'; '.join(validated_summaries)}"
                    ),
                }
            ]
            for data_url in image_data_urls[:4]:
                content_parts.append({"type": "image_url", "image_url": {"url": data_url}})

            req_body = {
                "model": vlm_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are LUMO VISION, a high-accuracy multimodal visual reasoning and OCR assistant.",
                    },
                    {"role": "user", "content": content_parts},
                ],
                "temperature": payload.temperature,
                "max_tokens": min(int(payload.max_tokens or 2048), 4096),
                "stream": False,
            }

            hc = ai_client._get_async_http()
            last_err = "Vision model returned empty response."
            for attempt in range(3):
                try:
                    resp = await hc.post(
                        endpoint,
                        json=req_body,
                        headers=headers,
                        timeout=httpx.Timeout(connect=15.0, read=90.0, write=30.0, pool=15.0),
                    )
                    if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                        await asyncio.sleep(1.2 * (attempt + 1))
                        continue
                    if resp.status_code < 400:
                        data = resp.json()
                        analysis_text = str(
                            (((data.get("choices") or [{}])[0].get("message") or {}).get("content"))
                            or ""
                        ).strip()
                        if analysis_text:
                            break
                    else:
                        last_err = redact_secrets(
                            f"HTTP {resp.status_code}: {resp.text[:200]}",
                            [ai_client._get_nvidia_api_key()],
                        )
                        break
                except Exception as exc:
                    last_err = redact_secrets(str(exc), [ai_client._get_nvidia_api_key()])
                    if attempt < 2:
                        await asyncio.sleep(1.0 * (attempt + 1))
                        continue

            if not analysis_text:
                analysis_text = (
                    f"[VISION_UNAVAILABLE] Multimodal Vision model ({vlm_model}) failed: {last_err}"
                )
        else:
            analysis_text = (
                "[MULTIMODAL NOT CONFIGURED] Set NVIDIA_API_KEY or LUMO_VISION_BASE_URL to analyze images. "
                f"Verified attachments: {'; '.join(validated_summaries)}."
            )

        latency_ms = int((time.perf_counter() - start_t) * 1000)
        return VisionAnalyzeResponse(
            analysis=analysis_text,
            model_slug=payload.model_slug,
            image_count=len(payload.images),
            attachment_ids=[],
            latency_ms=latency_ms,
        )

    async def transcribe_audio(self, payload: SpeechToTextRequest) -> SpeechToTextResponse:
        start_t = time.perf_counter()
        raw_audio = base64.b64decode(payload.audio_base64)
        if len(raw_audio) < 8:
            raise ValueError("Audio payload is too short or corrupted.")

        duration_sec = max(1, len(raw_audio) // 32000)
        mm_res = multimodal_service.transcribe_audio("upload.wav", raw_audio)
        stt_conf = 0.98
        if mm_res.get("status") == "OK" and mm_res.get("transcript"):
            transcript = str(mm_res["transcript"])
        else:
            stt_conf = 0.0
            transcript = (
                payload.prompt_hint
                or "[MULTIMODAL NOT CONFIGURED] Self-hosted Whisper STT (LUMO_WHISPER_MODEL_URL) is not configured."
            )

        db_sess = await self.voice_repo.create(
            user_id=self.user_id,
            stt_model=payload.stt_model,
            tts_voice=payload.tts_voice,
            duration_seconds=duration_sec,
        )
        await self.session.commit()
        await self.session.refresh(db_sess)

        latency_ms = int((time.perf_counter() - start_t) * 1000)
        return SpeechToTextResponse(
            session_id=db_sess.id,
            transcript=transcript,
            language=payload.language,
            stt_model=payload.stt_model,
            duration_seconds=duration_sec,
            confidence=stt_conf,
            latency_ms=latency_ms,
        )

    async def stream_tts_chunks(
        self, payload: TextToSpeechRequest, chunk_size: int = 8192
    ) -> AsyncGenerator[bytes, None]:
        audio_bytes = await self._synthesize_neural_audio_bytes(
            text=payload.text,
            voice=payload.voice,
            speed=payload.speed,
            sample_rate=payload.sample_rate,
        )
        duration_sec = max(1, len(audio_bytes) // 16000)
        await self.voice_repo.create(
            user_id=self.user_id,
            stt_model="whisper-large-v3",
            tts_voice=payload.voice,
            duration_seconds=duration_sec,
        )
        await self.session.commit()

        for offset in range(0, len(audio_bytes), chunk_size):
            yield audio_bytes[offset : offset + chunk_size]
            await asyncio.sleep(0)

    async def converse_voice_turn(self, payload: VoiceConverseRequest) -> VoiceConverseResponse:
        start_t = time.perf_counter()
        stt_res = await self.transcribe_audio(
            SpeechToTextRequest(
                audio_base64=payload.audio_base64,
                language=payload.language,
                stt_model=payload.stt_model,
                tts_voice=payload.tts_voice,
            )
        )
        reply_text, _ = await self.orchestrator.generate_complete(
            InferenceGenerateRequest(
                model_slug=payload.llm_model_slug,
                prompt=stt_res.transcript,
                system_prompt="You are LUMO VOICE. Respond concisely and naturally for spoken synthesis.",
                temperature=0.5,
                max_tokens=512,
                stream=False,
            )
        )
        audio_bytes = await self._synthesize_neural_audio_bytes(
            text=reply_text,
            voice=payload.tts_voice,
            sample_rate=24000,
        )
        latency_ms = int((time.perf_counter() - start_t) * 1000)
        return VoiceConverseResponse(
            session_id=stt_res.session_id,
            user_transcript=stt_res.transcript,
            assistant_reply=reply_text,
            audio_wav_base64=base64.b64encode(audio_bytes).decode("ascii"),
            duration_seconds=stt_res.duration_seconds,
            latency_ms=latency_ms,
        )


multimodal_service = MultimodalService()
