from __future__ import annotations

import pytest

from backend.app.ai.client import ai_client
from backend.app.ai.voice_mode import (
    RealTimeVoiceEngine,
    sanitize_text_for_speech,
    split_complete_sentences,
)


def test_sanitize_text_for_speech_strips_code_and_urls() -> None:
    raw = "Check **LUMO** at [https://projectxhub.in](https://projectxhub.in) and run:\n```python\nprint(1)\n```"
    spoken = sanitize_text_for_speech(raw)
    assert "**" not in spoken
    assert "https://" not in spoken
    assert "Code snippet displayed on screen" in spoken


def test_split_complete_sentences_streaming_buffer() -> None:
    sents, rem = split_complete_sentences("Namaste Prince! Kaise ho? Main LUMO")
    assert sents == ["Namaste Prince!", "Kaise ho?"]
    assert rem == "Main LUMO"


@pytest.mark.asyncio
async def test_voice_mode_honest_unconfigured_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    eng = RealTimeVoiceEngine()
    eng.stt_base_url = ""
    eng.tts_base_url = ""

    tts = await eng.synthesize_speech("Hello LUMO")
    assert tts["status"] in ("OK", "TTS_NOT_CONFIGURED")

    events = []
    async for evt in eng.stream_voice_turn("Mera architecture explain karo"):
        events.append(evt)
    assert events[0]["event"] == "error"
    assert events[0]["data"]["code"] == "MODEL_NOT_CONFIGURED"
