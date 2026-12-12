from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger("lumo.voice.neural")

# Hindi + Hinglish + English neural voice registry (Kokoro / Piper compatible IDs)
NEURAL_VOICE_PROFILES: Dict[str, Dict[str, str]] = {
    "hinglish_male": {
        "id": "hinglish_male",
        "label": "Aarav (Hinglish)",
        "lang": "hi-IN",
        "kokoro_voice": "hm_omega",
        "piper_voice": "hi_IN-pratham-medium",
    },
    "hinglish_female": {
        "id": "hinglish_female",
        "label": "Ananya (Hinglish)",
        "lang": "hi-IN",
        "kokoro_voice": "hf_alpha",
        "piper_voice": "hi_IN-priyamvada-medium",
    },
    "hindi_neural": {
        "id": "hindi_neural",
        "label": "Kavi (Hindi)",
        "lang": "hi-IN",
        "kokoro_voice": "hf_beta",
        "piper_voice": "hi_IN-rohan-medium",
    },
    "english_in": {
        "id": "english_in",
        "label": "Dev (Indian English)",
        "lang": "en-IN",
        "kokoro_voice": "am_michael",
        "piper_voice": "en_US-lessac-medium",
    },
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_MARKDOWN_STRIP_RE = re.compile(r"```[\s\S]*?```|`([^`]+)`|\*\*([^*]+)\*\*|\*([^*]+)\*|#+\s*|<!--[\s\S]*?-->")


def clean_text_for_speech(text: str) -> str:
    """Strips code fences, comments, and Markdown markers before neural TTS."""
    if not text:
        return ""
    cleaned = _MARKDOWN_STRIP_RE.sub(
        lambda m: (m.group(1) or m.group(2) or m.group(3) or " "),
        text,
    )
    cleaned = re.sub(r"https?://\S+", " link ", cleaned)
    cleaned = re.sub(r"\[\d{1,2}\]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_sentences_for_queue(text: str, max_chars: int = 240) -> List[str]:
    """Splits a reply into natural sentence chunks for low-latency MP3 streaming queue."""
    cleaned = clean_text_for_speech(text)
    if not cleaned:
        return []

    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    chunks: List[str] = []
    for part in raw_parts:
        if len(part) <= max_chars:
            chunks.append(part)
            continue
        words = part.split(" ")
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if len(cand) > max_chars and cur:
                chunks.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            chunks.append(cur)
    return chunks[:40]


def get_voice_status() -> Dict[str, Any]:
    stt_url = os.getenv("LUMO_STT_BASE_URL", "").strip().rstrip("/")
    tts_url = os.getenv("LUMO_TTS_BASE_URL", "").strip().rstrip("/")
    tts_engine = os.getenv("LUMO_TTS_ENGINE", "kokoro").strip().lower() or "kokoro"

    return {
        "ready": True,
        "stt": {
            "status": "READY" if stt_url else "NOT_CONFIGURED",
            "provider": "whisper_server" if stt_url else "browser_caption_only",
            "detail": (
                "Server Whisper STT active."
                if stt_url
                else "LUMO_STT_BASE_URL unset — browser speech used strictly as live caption fallback."
            ),
        },
        "tts": {
            "status": "READY" if tts_url else "NOT_CONFIGURED",
            "engine": tts_engine if tts_url else "NOT_CONFIGURED",
            "format": "audio/mpeg",
            "detail": (
                f"Neural {tts_engine} MP3 TTS active."
                if tts_url
                else "LUMO_TTS_BASE_URL unset — neural TTS unavailable (zero fake beep audio)."
            ),
        },
        "voices": list(NEURAL_VOICE_PROFILES.values()),
    }


async def synthesize_neural_mp3(
    *,
    text: str,
    voice_id: str = "hinglish_male",
    speed: float = 1.0,
) -> Tuple[Optional[bytes], Dict[str, Any]]:
    """
    Calls Kokoro (OpenAI-compatible `/v1/audio/speech`) or Piper (`/api/tts`) at LUMO_TTS_BASE_URL.
    STRICT ZERO-FAKE RULE: NEVER generates sine waves or beep WAVs when unset or unreachable.
    """
    tts_url = os.getenv("LUMO_TTS_BASE_URL", "").strip().rstrip("/")
    if not tts_url:
        return None, {
            "status": "NOT_CONFIGURED",
            "detail": "LUMO_TTS_BASE_URL is not configured. Add a Kokoro or Piper server URL to enable neural MP3 voice.",
        }

    cleaned = clean_text_for_speech(text)[:1200]
    if not cleaned:
        return None, {"status": "EMPTY_TEXT", "detail": "No speakable text provided."}

    profile = NEURAL_VOICE_PROFILES.get(voice_id, NEURAL_VOICE_PROFILES["hinglish_male"])
    engine = os.getenv("LUMO_TTS_ENGINE", "kokoro").strip().lower()
    api_key = os.getenv("LUMO_TTS_API_KEY", "").strip()
    headers = {"Accept": "audio/mpeg"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            if engine == "piper":
                r = await client.post(
                    f"{tts_url}/api/tts",
                    headers={**headers, "Content-Type": "application/json"},
                    json={"text": cleaned, "voice": profile["piper_voice"], "format": "mp3"},
                )
            else:
                # Default: Kokoro-FastAPI / OpenAI-compatible speech endpoint
                endpoint = tts_url if tts_url.endswith("/audio/speech") else f"{tts_url}/v1/audio/speech"
                r = await client.post(
                    endpoint,
                    headers={**headers, "Content-Type": "application/json"},
                    json={
                        "model": os.getenv("LUMO_TTS_MODEL", "kokoro"),
                        "voice": profile["kokoro_voice"],
                        "input": cleaned,
                        "response_format": "mp3",
                        "speed": max(0.7, min(1.35, float(speed))),
                    },
                )

        if r.status_code >= 400 or not r.content:
            return None, {
                "status": "TTS_UPSTREAM_ERROR",
                "http_status": r.status_code,
                "detail": f"Neural TTS server returned HTTP {r.status_code}.",
            }
        return r.content, {
            "status": "OK",
            "content_type": r.headers.get("content-type") or "audio/mpeg",
            "voice_id": profile["id"],
            "bytes": len(r.content),
        }
    except Exception as exc:
        logger.warning("Neural TTS request failed: %s", exc)
        return None, {"status": "TTS_UNREACHABLE", "detail": str(exc)[:180]}


async def transcribe_whisper_audio(
    *,
    audio_bytes: bytes,
    filename: str = "speech.webm",
    content_type: str = "audio/webm",
    language: str = "hi",
) -> Dict[str, Any]:
    """
    Calls server Whisper at `LUMO_STT_BASE_URL` (OpenAI-compatible `/v1/audio/transcriptions`).
    Returns honest NOT_CONFIGURED when unset so client stays in caption-only fallback.
    """
    stt_url = os.getenv("LUMO_STT_BASE_URL", "").strip().rstrip("/")
    if not stt_url:
        return {
            "ok": False,
            "status": "NOT_CONFIGURED",
            "detail": "LUMO_STT_BASE_URL is not configured. Using browser speech strictly as caption fallback.",
        }
    if not audio_bytes or len(audio_bytes) < 128:
        return {"ok": False, "status": "EMPTY_AUDIO", "detail": "Recorded audio clip is empty."}

    api_key = os.getenv("LUMO_STT_API_KEY", "").strip()
    headers: Dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    endpoint = stt_url if stt_url.endswith("/audio/transcriptions") else f"{stt_url}/v1/audio/transcriptions"
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            r = await client.post(
                endpoint,
                headers=headers,
                data={"model": os.getenv("LUMO_STT_MODEL", "whisper-1"), "language": language},
                files={"file": (filename, audio_bytes, content_type)},
            )
        if r.status_code >= 400:
            return {"ok": False, "status": "STT_UPSTREAM_ERROR", "http_status": r.status_code, "detail": "Whisper STT server error."}
        data = r.json() if r.content else {}
        return {
            "ok": True,
            "status": "OK",
            "provider": "whisper_server",
            "text": str(data.get("text") or "").strip(),
            "language": language,
        }
    except Exception as exc:
        logger.warning("Whisper STT failed: %s", exc)
        return {"ok": False, "status": "STT_UNREACHABLE", "detail": str(exc)[:180]}
