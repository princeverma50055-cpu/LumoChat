from __future__ import annotations

import pytest

from backend.app.ai.artifacts import (
    ArtifactsCanvasEngine,
    build_sandboxed_preview_html,
    extract_clean_artifact_code,
)
from backend.app.ai.client import ai_client


def test_artifact_versioning_and_restore() -> None:
    eng = ArtifactsCanvasEngine()
    art = eng.create_artifact("u1", "Hero Card", "html", "<h1>v1</h1>")
    assert art.current_version == 1

    eng.update_artifact(art.id, "<h1>v2</h1>", note="Updated heading")
    assert eng.get_artifact(art.id).current_version == 2

    restored = eng.restore_version(art.id, 1)
    assert restored is not None
    assert restored.code == "<h1>v1</h1>"
    assert restored.current_version == 3


def test_preview_builder_and_fence_extractor() -> None:
    raw = "```svg\n<svg><circle r='10'/></svg>\n```"
    assert extract_clean_artifact_code(raw) == "<svg><circle r='10'/></svg>"
    html = build_sandboxed_preview_html("mermaid", "graph TD\n A-->B")
    assert "mermaid.min.js" in html


@pytest.mark.asyncio
async def test_artifact_generate_honest_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    eng = ArtifactsCanvasEngine()
    events = []
    async for evt in eng.generate_stream("Build an animated pricing card", artifact_type="html"):
        events.append(evt)
    assert events[0]["event"] == "error"
    assert events[0]["data"]["code"] == "MODEL_NOT_CONFIGURED"
