from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import importlib.util
import json
import logging
import os
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Literal, Optional
import uuid

import httpx

from app.ai.client import InferenceConfigurationError, ai_client, redact_secrets
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.registry import model_registry
from app.core.contracts import InferenceBackendType, LumoErrorCode

logger = logging.getLogger("lumo.ai.voice_mode")

VoiceLanguage = Literal["auto", "en", "hi", "hinglish"]
STREAM_TIMEOUT = httpx.Timeout(connect=15.0, read=None, write=30.0, pool=15.0)

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RAW_URL_RE = re.compile(r"https?://[^\s)]+")
_MD_SYMBOLS_RE = re.compile(r"[#*_~>|]+")
_EMOJI_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\U00002700-\U000027BF\u2600-\u26FF]+",
    flags=re.UNICODE,
)
_MULTI_WS_RE = re.compile(r"\s+")
_SENTENCE_END_RE = re.compile(r"([.!?।]+(?:\s+|$))")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


@dataclass(frozen=True)
class VoicePersona:
    id: str
    name: str
    voice_code: str          # Kokoro / OpenAI-compatible TTS voice ID
    edge_voice: str          # Primary zero-config Neural voice (edge-tts)
    hindi_edge_voice: str    # Hindi/Devanagari Neural voice (edge-tts)
    language_hint: str
    description: str
    system_style: str


VOICE_PERSONAS: Dict[str, VoicePersona] = {
    "kabir-hinglish": VoicePersona(
        id="kabir-hinglish",
        name="Kabir (Natural Hinglish & Indian EN)",
        voice_code="am_adam",
        edge_voice="en-IN-PrabhatNeural",
        hindi_edge_voice="hi-IN-MadhurNeural",
        language_hint="hinglish",
        description="Warm, natural Indian male voice fluent in Hinglish, Hindi, and English.",
        system_style=(
            "Respond like a warm, sharp Indian friend & co-pilot in natural Hinglish or English "
            "matching the user's tone. Use short, natural spoken sentences with zero markdown clutter."
        ),
    ),
    "meera-hi": VoicePersona(
        id="meera-hi",
        name="Meera (Natural Hindi & Hinglish)",
        voice_code="af_bella",
        edge_voice="hi-IN-SwaraNeural",
        hindi_edge_voice="hi-IN-SwaraNeural",
        language_hint="hi",
        description="Expressive, realistic Indian female neural voice for Hindi and Hinglish.",
        system_style=(
            "Speak warmly and naturally in conversational Hindi or Hinglish. "
            "Keep sentences smooth, expressive, and easy to listen to."
        ),
    ),
    "aria-en": VoicePersona(
        id="aria-en",
        name="Aria (Expressive Indian English)",
        voice_code="af_bella",
        edge_voice="en-IN-NeerjaNeural",
        hindi_edge_voice="hi-IN-SwaraNeural",
        language_hint="en",
        description="Clear, energetic neural voice optimized for rapid voice Q&A.",
        system_style=(
            "Respond in clear, natural spoken English. Keep answers concise, well-paced, "
            "and structured for voice listening."
        ),
    ),
    "nova-pro": VoicePersona(
        id="nova-pro",
        name="Nova (Technical Co-Pilot)",
        voice_code="af_nova",
        edge_voice="en-US-AvaMultilingualNeural",
        hindi_edge_voice="hi-IN-SwaraNeural",
        language_hint="en",
        description="Sharp multilingual engineering co-pilot voice for architecture & debugging.",
        system_style=(
            "You are a senior engineering voice co-pilot. Explain technical concepts clearly in "
            "spoken language and summarize code logic concisely."
        ),
    ),
    "atlas-calm": VoicePersona(
        id="atlas-calm",
        name="Atlas (Deep Story & Briefing)",
        voice_code="bm_george",
        edge_voice="en-GB-RyanNeural",
        hindi_edge_voice="hi-IN-MadhurNeural",
        language_hint="auto",
        description="Calm, authoritative neural voice for deep research summaries and storytelling.",
        system_style=(
            "Deliver rich, calm, well-paced spoken explanations suitable for audio briefings and stories."
        ),
    ),
}


def is_edge_tts_installed() -> bool:
    return importlib.util.find_spec("edge_tts") is not None


def sanitize_text_for_speech(raw_text: str, max_chars: int = 2500) -> str:
    """
    Converts Markdown-heavy LLM output into clean, natural spoken prose
    so neural TTS engines do not read out asterisks, backticks, emojis, or raw URLs.
    """
    if not raw_text:
        return ""
    text = _CODE_FENCE_RE.sub(" Code snippet displayed on screen. ", raw_text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _RAW_URL_RE.sub(" link on screen ", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text = _MD_SYMBOLS_RE.sub(" ", text)
    text = _EMOJI_RE.sub(" ", text)
    text = _MULTI_WS_RE.sub(" ", text).strip()
    return text[:max_chars]


def split_complete_sentences(buffer: str, max_clause_chars: int = 160) -> tuple[List[str], str]:
    """
    Extracts complete sentences from a streaming token buffer for low-latency TTS playback.
    Also splits overly long clauses on commas/semicolons so first audio plays within ~1s.
    """
    parts = _SENTENCE_END_RE.split(buffer)
    complete: List[str] = []
    if len(parts) > 1:
        idx = 0
        while idx + 1 < len(parts):
            sentence = (parts[idx] + parts[idx + 1]).strip()
            if sentence:
                complete.append(sentence)
            idx += 2
        remainder = parts[-1] if len(parts) % 2 == 1 else ""
    else:
        remainder = buffer

    if len(remainder) >= max_clause_chars:
        split_at = max(remainder.rfind(", "), remainder.rfind("; "), remainder.rfind(" — "))
        if split_at >= 50:
            complete.append(remainder[: split_at + 1].strip())
            remainder = remainder[split_at + 1 :].lstrip()

    return complete, remainder


def _resolve_edge_voice(persona: VoicePersona, text: str, language: VoiceLanguage) -> str:
    if _DEVANAGARI_RE.search(text) or language == "hi":
        return persona.hindi_edge_voice
    if language == "hinglish" and persona.id in ("kabir-hinglish", "meera-hi"):
        return persona.edge_voice
    return persona.edge_voice


class RealTimeVoiceEngine:
    """
    Real-Time Neural Voice Orchestrator for LUMO AI.
    TTS Cascade:
      1. Self-hosted Kokoro / Piper / OpenAI-compatible TTS (when LUMO_TTS_BASE_URL is set)
      2. Zero-config Neural TTS via edge-tts (Microsoft Neural Hindi/Hinglish/Indian-EN MP3)
      3. Browser SpeechSynthesis fallback (only if both server engines are unavailable)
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

    def _has_neural_tts(self) -> bool:
        return bool(self.tts_base_url) or is_edge_tts_installed()

    def get_readiness(self) -> Dict[str, Any]:
        llm_ready = ai_client.is_configured()
        stt_ready = bool(self.stt_base_url)
        edge_ready = is_edge_tts_installed()
        tts_ready = bool(self.tts_base_url) or edge_ready
        tts_engine = (
            "self_hosted_kokoro_piper"
            if self.tts_base_url
            else ("neural_edge_tts" if edge_ready else "browser_speech_synthesis_fallback")
        )
        return {
            "ready": llm_ready,
            "llm_configured": llm_ready,
            "stt_configured": stt_ready,
            "tts_configured": tts_ready,
            "stt_engine": "self_hosted_whisper" if stt_ready else "browser_web_speech_fallback",
            "tts_engine": tts_engine,
            "personas": [
                {
                    "id": p.id,
                    "name": p.name,
                    "language_hint": p.language_hint,
                    "description": p.description,
                    "neural_voice": p.edge_voice,
                }
                for p in VOICE_PERSONAS.values()
            ],
            "detail": (
                None
                if llm_ready
                else "Set NVIDIA_API_KEY or LUMO_INFERENCE_BASE_URL for AI voice responses."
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

        ext = (
            "wav"
            if "wav" in mime_type
            else ("mp3" if "mpeg" in mime_type or "mp3" in mime_type else "webm")
        )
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

    async def _synthesize_via_edge_tts(
        self,
        spoken: str,
        persona: VoicePersona,
        speed: float,
        language: VoiceLanguage = "auto",
    ) -> Optional[Dict[str, Any]]:
        if not is_edge_tts_installed():
            return None
        try:
            import edge_tts  # type: ignore

            t0 = time.perf_counter()
            clamped_speed = max(0.7, min(1.4, float(speed)))
            rate_pct = int(round((clamped_speed - 1.0) * 100))
            rate_str = f"{rate_pct:+d}%"
            voice_name = _resolve_edge_voice(persona, spoken, language)

            async def _collect_mp3() -> bytes:
                comm = edge_tts.Communicate(text=spoken, voice=voice_name, rate=rate_str)
                chunks: List[bytes] = []
                async for item in comm.stream():
                    if item.get("type") == "audio" and item.get("data"):
                        chunks.append(item["data"])
                return b"".join(chunks)

            audio_bytes = await asyncio.wait_for(_collect_mp3(), timeout=14.0)
            if not audio_bytes:
                return None

            b64 = base64.b64encode(audio_bytes).decode("ascii")
            return {
                "status": "OK",
                "provider": "neural_edge_tts",
                "voice": voice_name,
                "mime_type": "audio/mpeg",
                "audio_base64": b64,
                "data_url": f"data:audio/mpeg;base64,{b64}",
                "spoken_text": spoken,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            logger.warning("edge-tts synthesis failed: %s", exc)
            return None

    async def synthesize_speech(
        self,
        text: str,
        persona_id: str = "kabir-hinglish",
        speed: float = 1.0,
        language: VoiceLanguage = "auto",
    ) -> Dict[str, Any]:
        spoken = sanitize_text_for_speech(text)
        if not spoken:
            return {"status": "EMPTY", "audio_base64": None, "spoken_text": ""}

        persona = VOICE_PERSONAS.get(persona_id) or VOICE_PERSONAS["kabir-hinglish"]

        # 1. Try self-hosted Kokoro / Piper / OpenAI-compatible TTS if configured
        if self.tts_base_url:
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
            try:
                t0 = time.perf_counter()
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(endpoint, headers=headers, json=payload)
                    if resp.status_code < 400 and resp.content:
                        b64 = base64.b64encode(resp.content).decode("ascii")
                        return {
                            "status": "OK",
                            "provider": "self_hosted_tts",
                            "voice": persona.voice_code,
                            "mime_type": "audio/mpeg",
                            "audio_base64": b64,
                            "data_url": f"data:audio/mpeg;base64,{b64}",
                            "spoken_text": spoken,
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        }
            except Exception as exc:
                logger.warning("Self-hosted TTS failed, trying edge-tts fallback: %s", exc)

        # 2. Zero-config realistic neural TTS via edge-tts
        edge_res = await self._synthesize_via_edge_tts(
            spoken=spoken, persona=persona, speed=speed, language=language
        )
        if edge_res:
            return edge_res

        return {
            "status": "TTS_NOT_CONFIGURED",
            "audio_base64": None,
            "spoken_text": spoken,
            "detail": "Server neural TTS unavailable; using browser SpeechSynthesis fallback.",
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
            yield {
                "event": "error",
                "data": {"code": "EMPTY_TRANSCRIPT", "error": "No speech transcript provided."},
            }
            return

        if not ai_client.is_configured():
            yield {
                "event": "error",
                "data": {
                    "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                    "error": (
                        "MODEL_NOT_CONFIGURED — Set NVIDIA_API_KEY or LUMO_INFERENCE_BASE_URL "
                        "for real-time AI voice conversations."
                    ),
                },
            }
            return

        persona = VOICE_PERSONAS.get(persona_id) or VOICE_PERSONAS["kabir-hinglish"]
        model = model_registry.get_model(model_slug)
        neural_tts_ready = self._has_neural_tts()

        lang_directive = {
            "hinglish": (
                "Reply in warm, natural conversational Hinglish (everyday spoken Indian English + Hindi) "
                "unless the user speaks pure English."
            ),
            "hi": "Reply in clear, natural spoken Hindi (Devanagari script) so neural Hindi TTS sounds 100% realistic.",
            "en": "Reply in crisp, natural spoken English.",
            "auto": "Automatically match the user's spoken language (English, Hindi, or Hinglish).",
        }.get(language, persona.system_style)

        system_prompt = (
            f"You are LUMO Real-Time Voice Assistant ({persona.name}).\n"
            f"{persona.system_style}\n"
            f"{lang_directive}\n"
            "VOICE RULES: Speak like a real human on a live call. No bullet lists, no markdown symbols, "
            "no emojis, and keep replies concise (2 to 5 natural sentences unless the user asks for a long story)."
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
                "tts_backend_ready": neural_tts_ready,
            },
        }

        backend = ai_client.resolve_backend_type()
        url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()
        headers = ai_client._build_request_headers(backend, stream=True)
        api_key_secret = ai_client._get_nvidia_api_key()

        payload: Dict[str, Any] = {
            "model": model.resolve_upstream_model(),
            "messages": messages,
            "temperature": 0.6,
            "max_tokens": min(1024, model.max_output_tokens),
            "stream": True,
        }
        # Disable hidden reasoning delay for real-time voice so first sentence speaks in ~1s
        if backend == InferenceBackendType.NVIDIA_NIM:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        sentence_buf = ""
        full_reply: List[str] = []
        chunk_index = 0
        last_err = "Voice inference returned empty response."
        emitted_any = False

        for attempt in range(3):
            think_filter = ThinkTagStreamFilter()
            try:
                async with http_client.stream(
                    "POST",
                    url,
                    json=payload,
                    timeout=STREAM_TIMEOUT,
                    headers=headers,
                ) as resp:
                    if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                        body = (await resp.aread()).decode("utf-8", "ignore")[:200]
                        last_err = redact_secrets(
                            f"HTTP {resp.status_code}: {body}", [api_key_secret]
                        )
                        await asyncio.sleep(1.0 * (attempt + 1))
                        continue

                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", "ignore")[:200]
                        raise InferenceConfigurationError(
                            LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                            redact_secrets(
                                f"Inference server returned HTTP {resp.status_code}: {body}",
                                [api_key_secret],
                            ),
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
                                clean_delta = think_filter.feed(str(delta))
                                if clean_delta:
                                    emitted_any = True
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
                                        if neural_tts_ready:
                                            tts_res = await self.synthesize_speech(
                                                spoken_sent,
                                                persona_id=persona.id,
                                                speed=speed,
                                                language=language,
                                            )
                                            audio_data_url = tts_res.get("data_url")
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
                    emitted_any = True
                    full_reply.append(tail)
                    sentence_buf += tail
                    yield {"event": "token", "data": {"delta": tail, "model": model.slug}}

                final_rem = sanitize_text_for_speech(sentence_buf)
                if final_rem and not ai_client.is_cancelled(req_id):
                    chunk_index += 1
                    audio_data_url = None
                    if neural_tts_ready:
                        tts_res = await self.synthesize_speech(
                            final_rem,
                            persona_id=persona.id,
                            speed=speed,
                            language=language,
                        )
                        audio_data_url = tts_res.get("data_url")
                    yield {
                        "event": "speech_chunk",
                        "data": {
                            "index": chunk_index,
                            "spoken_text": final_rem,
                            "audio_data_url": audio_data_url,
                        },
                    }
                break
            except Exception as exc:
                last_err = redact_secrets(str(exc), [api_key_secret])
                if not emitted_any and attempt < 2:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                yield {
                    "event": "error",
                    "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": last_err},
                }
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
