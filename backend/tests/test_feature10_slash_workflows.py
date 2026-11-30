from __future__ import annotations

import pytest

from backend.app.ai.client import ai_client
from backend.app.ai.slash_workflows import (
    SlashWorkflowEngine,
    parse_slash_invocation,
    render_template,
)


def test_parse_slash_invocation_and_template_defaults() -> None:
    cmd, flags, body = parse_slash_invocation('/audit --lang=python --focus="sql injection" def f(): pass')
    assert cmd == "audit"
    assert flags == {"lang": "python", "focus": "sql injection"}
    assert body == "def f(): pass"

    rendered = render_template("Lang={{lang|js}}, Tone={{tone|strict}}, Code={{input}}", {**flags, "input": body})
    assert "Lang=python" in rendered
    assert "Tone=strict" in rendered
    assert "def f(): pass" in rendered


@pytest.mark.asyncio
async def test_custom_workflow_crud_and_honest_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    eng = SlashWorkflowEngine()

    wf = eng.create_workflow(
        command="/roast",
        title="Code Roast",
        description="Brutal honest code review",
        system_prompt="Roast the code constructively.",
        user_template="Code: {{input}}",
    )
    assert wf.command == "roast"

    preview = eng.preview_invocation("/roast print('hi')")
    assert preview["command"] == "/roast"
    assert "print('hi')" in preview["expanded_steps"][0]["rendered_user_prompt"]

    events = []
    async for evt in eng.run_stream("/roast print('hi')"):
        events.append(evt)
    assert events[0]["event"] == "error"
    assert events[0]["data"]["code"] == "MODEL_NOT_CONFIGURED"

    assert eng.delete_workflow("roast") is True
