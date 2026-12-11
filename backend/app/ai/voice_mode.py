from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import logging
import os
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Literal, Optional
import uuid

import httpx

from app.ai.client import InferenceConfigurationError, ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.voice_mode")

VoiceLanguage = Literal["auto", "en", "hi", "hinglish"]

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RAW_URL_RE = re.compile(r"https?://[^\s)]+")
_MD_SYMBOLS_RE = re.compile(r"[#*_~>|]+")
_MULTI_WS_RE = re.compile(r"\s+")
_SENTENCE_END_RE = re.compile(r"([.!?।]+(?:\s+|$))")


@dataclass(frozen=True)
class VoicePersona:
    id: str
    name: str
    voice_code: str
    language_hint: str
    description: str
    system_style: str


VOICE_PERSONAS: Dict[str, VoicePersona] = {
    "kabir-hinglish": VoicePersona(
        id="kabir-hinglish",
        name="Kabir (Natural Hinglish & Indian English)",
        voice_code="am_adam",
        language_hint="hinglish",
        description="Warm, natural Indian conversational voice fluent in Hinglish and English.",
        system_style=(
            "Respond in natural, conversational Indian English or Hinglish matching the user's tone. "
            "Keep spoken sentences crisp, clear, and easy to listen to without heavy markdown tables."
        ),
    ),
    "aria-en": VoicePersona(
        id="aria-en",
        name="Aria (Expressive English)",
        voice_code="af_bella",
        language_hint="en",
        description="Clear, energetic assistant voice optimized for rapid voice Q&A.",
        system_style=(
            "Respond in clear, natural spoken English. Keep answers concise, well-paced, "
            "and structured for voice listening."
        ),
    ),
    "nova-pro": VoicePersona(
        id="nova-pro",
        name="Nova (Technical Co-Pilot)",
        voice_code="af_nova",
        language_hint="en",
        description="Sharp engineering co-pilot voice for architecture, debugging, and brainstorming.",
        system_style=(
            "You are a senior engineering voice co-pilot. Explain technical concepts clearly in "
            "spoken language and summarize code logic concisely."
        ),
    ),
    "atlas-calm": VoicePersona(
        id="atlas-calm",
        name="Atlas (Deep Story & Briefing)",
        voice_code="bm_george",
        language_hint="auto",
        description="Calm, authoritative voice for deep research summaries and storytelling.",
        system_style=(
            "Deliver rich, calm, well-paced spoken explanations suitable for audio briefings."
        ),
    ),
}


def sanitize_text_for_speech(raw_text: str, max_chars: int = 2500) -> str:
    """
    Converts Markdown-heavy LLM output into clean, natural spoken prose
    so TTS engines do not read out asterisks, backticks, or raw URLs.
    """
    if not raw_text:
        return ""
    text = _CODE_FENCE_RE.sub(" Code snippet displayed on screen. ", raw_text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _RAW_URL_RE.sub(" link on screen ", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text = _MD_SYMBOLS_RE.sub(" ", text)
    text = _MULTI_WS_RE.sub(" ", text).strip()
    return text[:max_chars]


def split_complete_sentences(buffer: str) -> tuple[List[str], str]:
    """
    Extracts complete sentences from a streaming token buffer for low-latency TTS chunks.
    Returns (complete_sentences, remaining_partial_buffer).
    """
    parts = _SENTENCE_END_RE.split(buffer)
    if len(parts) <= 1:
        return [], buffer

    complete: List[str] = []
    idx = 0
    while idx + 1 < len(parts):
        sentence = (parts[idx] + parts[idx + 1]).strip()
        if sentence:
            complete.append(sentence)
        idx += 2

    remainder = parts[-1] if len(parts) % 2 == 1 else ""
    return complete, remainder


class RealTimeVoiceEngine:
    """
    Real-Time Voice Mode Orchestrator for LUMO AI.
    Integrates self-hosted Whisper STT + Kokoro/Piper TTS + Self-Hosted LLM SSE,
    while reporting honest readiness so the frontend can seamlessly use Web Speech API
    when local audio servers are not running.
    """

    def __init__(self) -> None:
        self.stt_base_url = (
            os.getenv("LUMO_STT_BASE_URL") or os.getenv("WHISPER_BASE_URL") or ""
        ).strip().rstrip("/")
        self.tts_base_url = (
            os.getenv("LUMO_TTS_BASE_URL") or os.getenv("KOKORO_BASE_URL") or ""
        ).strip().rstrip("/")
        self.stt_model = os.getenv("LUMO_STT_MODEL", "whisper-large-v3-turbo").strip()
        self.tts_model = os.getenv("LUMO_TTS_MODEL", "kokoro").strip()

    def get_readiness(self) -> Dict[str, Any]:
        llm_ready = ai_client.is_configured()
        stt_ready = bool(self.stt_base_url)
        tts_ready = bool(self.tts_base_url)
        return {
            "ready": llm_ready,
            "llm_configured": llm_ready,
            "stt_configured": stt_ready,
            "tts_configured": tts_ready,
            "stt_engine": "self_hosted_whisper" if stt_ready else "browser_web_speech_fallback",
            "tts_engine": "self_hosted_kokoro_piper" if tts_ready else "browser_speech_synthesis_fallback",
            "personas": [
                {
                    "id": p.id,
                    "name": p.name,
                    "language_hint": p.language_hint,
                    "description": p.description,
                }
                for p in VOICE_PERSONAS.values()
            ],
            "detail": (
                None
                if llm_ready
                else "Configure LUMO_INFERENCE_BASE_URL for AI voice responses (optional: LUMO_STT_BASE_URL & LUMO_TTS_BASE_URL)."
            ),
        }

    async def transcribe_audio(
        self,
        audio_base64: str,
        mime_type: str = "audio/webm",
        language: VoiceLanguage = "auto",
    ) -> Dict[str, Any]:
        if not self.stt_base_url:
            return {
                "status": "STT_NOT_CONFIGURED",
                "text": "",
                "detail": (
                    "LUMO_STT_BASE_URL is not configured; using browser SpeechRecognition fallback."
                ),
            }

        try:
            raw_b64 = audio_base64.split(",", 1)[-1].strip()
            audio_bytes = base64.b64decode(raw_b64)
        except Exception as exc:
            raise ValueError(f"Invalid base64 audio payload: {exc}") from exc

        if len(audio_bytes) < 64:
            raise ValueError("Audio recording is too short.")

        ext = "wav" if "wav" in mime_type else ("mp3" if "mpeg" in mime_type or "mp3" in mime_type else "webm")
        endpoint = (
            self.stt_base_url
            if self.stt_base_url.endswith("/transcriptions")
            else f"{self.stt_base_url}/v1/audio/transcriptions"
        )

        form_data: Dict[str, str] = {"model": self.stt_model}
        if language in ("en", "hi"):
            form_data["language"] = language
        elif language == "hinglish":
            form_data["prompt"] = "Transcribe natural Hindi and Indian English (Hinglish) accurately."

        headers: Dict[str, str] = {}
        api_key = os.getenv("LUMO_STT_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                endpoint,
                headers=headers,
                data=form_data,
                files={"file": (f"recording.{ext}", audio_bytes, mime_type)},
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"STT server returned HTTP {resp.status_code}: {resp.text[:200]}")
            data = resp.json()

        return {
            "status": "OK",
            "text": str(data.get("text") or "").strip(),
            "language": language,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    async def synthesize_speech(
        self,
        text: str,
        persona_id: str = "kabir-hinglish",
        speed: float = 1.0,
    ) -> Dict[str, Any]:
        spoken = sanitize_text_for_speech(text)
        if not spoken:
            return {"status": "EMPTY", "audio_base64": None, "spoken_text": ""}

        if not self.tts_base_url:
            return {
                "status": "TTS_NOT_CONFIGURED",
                "audio_base64": None,
                "spoken_text": spoken,
                "detail": "LUMO_TTS_BASE_URL is not configured; using browser SpeechSynthesis.",
            }

        persona = VOICE_PERSONAS.get(persona_id) or VOICE_PERSONAS["kabir-hinglish"]
        endpoint = (
            self.tts_base_url
            if self.tts_base_url.endswith("/speech")
            else f"{self.tts_base_url}/v1/audio/speech"
        )
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        api_key = os.getenv("LUMO_TTS_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": self.tts_model,
            "input": spoken,
            "voice": persona.voice_code,
            "speed": max(0.7, min(1.4, float(speed))),
            "response_format": "mp3",
        }

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"TTS server returned HTTP {resp.status_code}: {resp.text[:200]}")
            b64 = base64.b64encode(resp.content).decode("ascii")

        return {
            "status": "OK",
            "mime_type": "audio/mpeg",
            "audio_base64": b64,
            "data_url": f"data:audio/mpeg;base64,{b64}",
            "spoken_text": spoken,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    async def stream_voice_turn(
        self,
        transcript: str,
        history: Optional[List[Dict[str, str]]] = None,
        persona_id: str = "kabir-hinglish",
        language: VoiceLanguage = "hinglish",
        model_slug: str = "lumo-pro",
        speed: float = 1.0,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        req_id = request_id or f"voice-{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        clean_transcript = (transcript or "").strip()[:4000]
        if not clean_transcript:
            yield {"event": "error", "data": {"code": "EMPTY_TRANSCRIPT", "error": "No speech transcript provided."}}
            return

        if not ai_client.is_configured():
            yield {
                "event": "error",
                "data": {
                    "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                    "error": (
                        "MODEL_NOT_CONFIGURED — Connect a self-hosted inference server "
                        "(LUMO_INFERENCE_BASE_URL) for real-time AI voice conversations."
                    ),
                },
            }
            return

        persona = VOICE_PERSONAS.get(persona_id) or VOICE_PERSONAS["kabir-hinglish"]
        model = model_registry.get_model(model_slug)

        lang_directive = {
            "hinglish": "Reply in natural conversational Hinglish (mix of Hindi and English in Roman script) unless the user speaks pure English.",
            "hi": "Reply in clear, natural Hindi/Hinglish.",
            "en": "Reply in crisp, natural English.",
            "auto": "Automatically match the user's spoken language (English, Hindi, or Hinglish).",
        }.get(language, persona.system_style)

        system_prompt = (
            f"You are LUMO Real-Time Voice Assistant ({persona.name}).\n"
            f"{persona.system_style}\n"
            f"{lang_directive}\n"
            "Keep responses direct, warm, and naturally speakable (under 140 words unless asked for deep detail)."
        )

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in (history or [])[-8:]:
            role = str(turn.get("role") or "user")
            content = str(turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content[:2000]})
        messages.append({"role": "user", "content": clean_transcript})

        yield {
            "event": "voice_turn_started",
            "data": {
                "request_id": req_id,
                "persona": persona.id,
                "language": language,
                "model_slug": model.slug,
                "tts_backend_ready": bool(self.tts_base_url),
            },
        }

        backend = ai_client.resolve_backend_type()
        url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()
        payload = {
            "model": model.resolve_upstream_model(),
            "messages": messages,
            "temperature": 0.55,
            "max_tokens": min(1024, model.max_output_tokens),
            "stream": True,
        }

        think_filter = ThinkTagStreamFilter()
        sentence_buf = ""
        full_reply: List[str] = []
        chunk_index = 0

        try:
            async with http_client.stream("POST", url, json=payload, timeout=120.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True)) as resp:
                if resp.status_code >= 400:
                    raise InferenceConfigurationError(
                        LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                        f"Inference server returned HTTP {resp.status_code}",
                    )
                async for line in resp.aiter_lines():
                    if ai_client.is_cancelled(req_id):
                        break
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = (
                            ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
                            or ""
                        )
                        if delta:
                            clean_delta = think_filter.feed(delta)
                            if clean_delta:
                                full_reply.append(clean_delta)
                                sentence_buf += clean_delta
                                yield {
                                    "event": "token",
                                    "data": {"delta": clean_delta, "model": model.slug},
                                }

                                sentences, sentence_buf = split_complete_sentences(sentence_buf)
                                for sent in sentences:
                                    spoken_sent = sanitize_text_for_speech(sent)
                                    if not spoken_sent:
                                        continue
                                    chunk_index += 1
                                    audio_data_url: Optional[str] = None
                                    if self.tts_base_url:
                                        try:
                                            tts_res = await self.synthesize_speech(
                                                spoken_sent, persona_id=persona.id, speed=speed
                                            )
                                            audio_data_url = tts_res.get("data_url")
                                        except Exception as tts_exc:
                                            logger.warning("Sentence TTS failed: %s", tts_exc)
                                    yield {
                                        "event": "speech_chunk",
                                        "data": {
                                            "index": chunk_index,
                                            "spoken_text": spoken_sent,
                                            "audio_data_url": audio_data_url,
                                        },
                                    }
                    except json.JSONDecodeError:
                        continue

            tail = think_filter.flush()
            if tail:
                full_reply.append(tail)
                sentence_buf += tail
                yield {"event": "token", "data": {"delta": tail, "model": model.slug}}

            final_rem = sanitize_text_for_speech(sentence_buf)
            if final_rem:
                chunk_index += 1
                audio_data_url = None
                if self.tts_base_url:
                    try:
                        tts_res = await self.synthesize_speech(
                            final_rem, persona_id=persona.id, speed=speed
                        )
                        audio_data_url = tts_res.get("data_url")
                    except Exception:
                        pass
                yield {
                    "event": "speech_chunk",
                    "data": {
                        "index": chunk_index,
                        "spoken_text": final_rem,
                        "audio_data_url": audio_data_url,
                    },
                }

        except Exception as exc:
            yield {"event": "error", "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": str(exc)}}
            return

        complete_text = "".join(full_reply).strip()
        yield {
            "event": "done",
            "data": {
                "request_id": req_id,
                "full_text": complete_text,
                "spoken_summary": sanitize_text_for_speech(complete_text),
                "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }


voice_engine = RealTimeVoiceEngine()
