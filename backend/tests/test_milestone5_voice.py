from __future__ import annotations

import pytest

from app.voice.neural_voice import (
    clean_text_for_speech,
    get_voice_status,
    split_sentences_for_queue,
    synthesize_neural_mp3,
    transcribe_whisper_audio,
)


def test_voice_sentence_splitter_cleans_markdown_and_hindi_purnaviram():
    raw = (
        "## Namaste [1]\n"
        "Aapka **LUMO** ready hai। ```python\nprint(1)\n``` "
        "Ab Hindi aur Hinglish dono stream honge! Check https://example.com"
    )
    clean = clean_text_for_speech(raw)
    assert "print(1)" not in clean
    assert "[1]" not in clean
    assert "LUMO" in clean

    sents = split_sentences_for_queue(raw)
    assert len(sents) >= 2
    assert any("LUMO" in s for s in sents)


@pytest.mark.asyncio
async def test_voice_honest_not_configured_zero_fake_audio(monkeypatch):
    monkeypatch.delenv("LUMO_STT_BASE_URL", raising=False)
    monkeypatch.delenv("LUMO_TTS_BASE_URL", raising=False)

    st = get_voice_status()
    assert st["ready"] is True
    assert st["stt"]["status"] == "NOT_CONFIGURED"
    assert st["tts"]["status"] == "NOT_CONFIGURED"
    assert len(st["voices"]) >= 4

    # Must return None (NEVER a fake beep WAV or sine wave)
    audio, meta = await synthesize_neural_mp3(text="Namaste duniya", voice_id="hinglish_male")
    assert audio is None
    assert meta["status"] == "NOT_CONFIGURED"

    stt_res = await transcribe_whisper_audio(audio_bytes=b"0" * 512)
    assert stt_res["ok"] is False
    assert stt_res["status"] == "NOT_CONFIGURED"
