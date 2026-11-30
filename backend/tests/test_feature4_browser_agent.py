from __future__ import annotations

import pytest

from backend.app.ai.browser_agent import BrowserAutomationAgent, validate_public_browser_url
from backend.app.ai.client import ai_client
from backend.app.net.safe_fetch import SSRFBlockedError


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://localhost:8000/admin",
        "http://127.0.0.1:11434/api/tags",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "ftp://example.com/file",
    ],
)
def test_browser_ssrf_guard_blocks_internal_urls(bad_url: str) -> None:
    with pytest.raises(SSRFBlockedError):
        validate_public_browser_url(bad_url)


@pytest.mark.asyncio
async def test_browser_agent_honest_model_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    agent = BrowserAutomationAgent()
    events = []
    async for evt in agent.run_stream("https://example.com", "Extract pricing"):
        events.append(evt)

    assert len(events) == 1
    assert events[0]["event"] == "error"
    assert events[0]["data"]["code"] == "MODEL_NOT_CONFIGURED"
