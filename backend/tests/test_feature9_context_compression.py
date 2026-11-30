from __future__ import annotations

import pytest

from backend.app.ai.client import ai_client
from backend.app.ai.context_compression import SmartContextCompressor, estimate_tokens


def test_estimate_tokens_handles_prose_and_code() -> None:
    assert estimate_tokens("Hello LUMO AI") >= 3
    code_tokens = estimate_tokens("```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```")
    assert code_tokens >= 10


@pytest.mark.asyncio
async def test_context_compression_preserves_recent_and_reduces_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    comp = SmartContextCompressor()

    long_msgs = [{"role": "system", "content": "You are LUMO."}]
    for i in range(10):
        long_msgs.append(
            {
                "role": "user",
                "content": f"Turn {i}: We decided the FastAPI backend deploys on Render with Neon PostgreSQL. " * 6,
            }
        )
        long_msgs.append(
            {
                "role": "assistant",
                "content": f"Acknowledged turn {i}. Here is the config:\n```python\nPORT = 8000 + {i}\n```",
            }
        )

    report = comp.analyze(long_msgs, max_context_tokens=512)
    assert report["needs_compression"] is True
    assert report["code_block_count"] == 10

    res = await comp.compress(long_msgs, strategy="preserve_code", keep_recent_turns=2)
    assert res.engine_used == "deterministic"
    assert res.compressed_message_count == 4  # system + summary + 2 recent
    assert res.tokens_saved > 0
    assert "```python" in res.summary_text
