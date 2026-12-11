from __future__ import annotations

import pytest

from app.ai.chat_pipeline import UnifiedChatPipeline
from app.ai.client import AIInferenceClient, ai_client
from app.ai.long_form import has_unclosed_code_fence, trim_continuation_overlap
from app.ai.orchestrator import AIOrchestrator
from app.ai.router import lumo_router
from app.schemas.ai import InferenceGenerateRequest
from backend.app.core.contracts import (
    InferenceBackendType,
    InferenceRequestContract,
    InferenceResponseContract,
)


def test_router_enforces_all_four_nvidia_tier_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NVIDIA_ARGON_MAX_TOKENS", raising=False)

    d_lite = lumo_router.route("hi", requested_model="lumo-lite")
    assert d_lite.model_slug == "lumo-lite"
    assert d_lite.max_output_tokens == 4096
    assert d_lite.supports_continuation is False

    d_pro = lumo_router.route("debug fastapi", requested_model="lumo-pro")
    assert d_pro.model_slug == "lumo-pro"
    assert d_pro.max_output_tokens == 16384
    assert d_pro.supports_continuation is False

    d_ultra = lumo_router.route("architect cluster", requested_model="lumo-pro-ultra")
    assert d_ultra.model_slug == "lumo-pro-ultra"
    assert d_ultra.max_output_tokens == 32768
    assert d_ultra.supports_continuation is False

    d_argon = lumo_router.route("build full codebase", requested_model="lumo-argon-ultra")
    assert d_argon.model_slug == "lumo-argon-ultra"
    assert d_argon.max_output_tokens is None
    assert d_argon.supports_continuation is True


def test_continuation_code_fence_and_overlap_trimming() -> None:
    part1 = "Code:\n```python\ndef add(a, b):\n    return a + b\n"
    assert has_unclosed_code_fence(part1) is True
    part2_raw = "```python\n    return a + b\n\ndef mul(a, b):\n    return a * b\n```"
    trimmed = trim_continuation_overlap(part1, part2_raw)
    assert "```python" not in trimmed
    assert trimmed.count("return a + b") == 0
    assert "def mul(a, b):" in trimmed
    assert trimmed.rstrip().endswith("```")


@pytest.mark.asyncio
async def test_orchestrator_separates_reasoning_sse_from_tokens() -> None:
    client = AIInferenceClient()

    def transport(req: InferenceRequestContract) -> InferenceResponseContract:
        return InferenceResponseContract(
            request_id=req.request_id,
            model_id=req.model_id,
            backend=InferenceBackendType.NVIDIA_NIM,
            content="Clean final answer.",
            reasoning_content="Hidden step-by-step thought.",
            prompt_tokens=15,
            completion_tokens=4,
            total_tokens=19,
            finish_reason="stop",
        )

    client._test_transport = transport
    orch = AIOrchestrator(client=client)
    events = [
        e async for e in orch.stream_with_fallback(
            InferenceGenerateRequest(model_slug="lumo-pro", prompt="Explain HNSW")
        )
    ]

    reasoning = "".join(e["data"]["delta"] for e in events if e["event"] == "reasoning")
    answer = "".join(e["data"]["delta"] for e in events if e["event"] == "token")
    assert "Hidden step-by-step thought." in reasoning
    assert "Hidden step-by-step thought." not in answer
    assert "Clean final answer." in answer


@pytest.mark.asyncio
async def test_argon_ultra_controlled_continuation_and_fence_preservation() -> None:
    client = AIInferenceClient()
    calls = {"n": 0}
    seen_caps = []

    def transport(req: InferenceRequestContract) -> InferenceResponseContract:
        calls["n"] += 1
        seen_caps.append(req.max_tokens)
        if calls["n"] == 1:
            return InferenceResponseContract(
                request_id=req.request_id,
                model_id=req.model_id,
                backend=InferenceBackendType.NVIDIA_NIM,
                content="```python\ndef part_one():\n    return 1\n",
                reasoning_content="Planning part 1.",
                finish_reason="length",
            )
        assert "INSIDE an open Markdown code fence" in req.messages[-1]["content"]
        return InferenceResponseContract(
            request_id=req.request_id,
            model_id=req.model_id,
            backend=InferenceBackendType.NVIDIA_NIM,
            content="```python\n    return 1\n\ndef part_two():\n    return 2\n```",
            reasoning_content="Finishing part 2.",
            finish_reason="stop",
        )

    client._test_transport = transport
    orch = AIOrchestrator(client=client, max_argon_continuations=4)
    events = [
        e async for e in orch.stream_with_fallback(
            InferenceGenerateRequest(model_slug="lumo-argon-ultra", prompt="Write two functions")
        )
    ]

    assert seen_caps == [None, None]
    assert any(e["event"] == "continuation" for e in events)
    final_code = "".join(e["data"]["delta"] for e in events if e["event"] == "token")
    assert "def part_one():" in final_code and "def part_two():" in final_code
    assert final_code.count("```") == 2
    done = [e["data"] for e in events if e["event"] == "done"][0]
    assert done["continuation_count"] == 1
    assert done["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_argon_ultra_runaway_cost_cap_and_cancellation() -> None:
    client = AIInferenceClient()
    calls = {"n": 0}

    def endless_length(req: InferenceRequestContract) -> InferenceResponseContract:
        calls["n"] += 1
        return InferenceResponseContract(
            request_id=req.request_id,
            model_id=req.model_id,
            backend=InferenceBackendType.NVIDIA_NIM,
            content=f"Section {calls['n']} output. ",
            finish_reason="length",
        )

    client._test_transport = endless_length
    orch = AIOrchestrator(client=client, max_argon_continuations=2)
    events = [
        e async for e in orch.stream_with_fallback(
            InferenceGenerateRequest(model_slug="lumo-argon-ultra", prompt="Write infinitely")
        )
    ]
    done = [e["data"] for e in events if e["event"] == "done"][0]
    assert calls["n"] == 3
    assert done["continuation_count"] == 2
    assert done["finish_reason"] == "continuation_limit"

    orch.cancel_request("cancel-argon-1")
    cancelled_events = [
        e async for e in orch.stream_with_fallback(
            InferenceGenerateRequest(model_slug="lumo-argon-ultra", prompt="Stop"),
            request_id="cancel-argon-1",
        )
    ]
    c_done = [e["data"] for e in cancelled_events if e["event"] == "done"][0]
    assert c_done["finish_reason"] == "cancelled"
    assert c_done["continuation_count"] == 0


@pytest.mark.asyncio
async def test_unified_pipeline_streams_reasoning_separately(monkeypatch: pytest.MonkeyPatch) -> None:
    def transport(req: InferenceRequestContract) -> InferenceResponseContract:
        return InferenceResponseContract(
            request_id=req.request_id,
            model_id=req.model_id,
            backend=InferenceBackendType.NVIDIA_NIM,
            content="GPU parallel speed.",
            reasoning_content="Checking CUDA cores.",
            finish_reason="stop",
        )

    monkeypatch.setattr(ai_client, "_test_transport", transport)
    pipe = UnifiedChatPipeline()
    events = [
        e async for e in pipe.stream_chat_turn(
            prompt="Explain GPUs",
            model_slug="lumo-pro",
            auto_route=False,
            firewall_enabled=True,
            memory_enabled=False,
        )
    ]
    assert any(e["event"] == "reasoning" for e in events)
    complete = [e["data"] for e in events if e["event"] == "pipeline_complete"][0]
    assert "GPU parallel speed." in complete["final_text"]
    assert "Checking CUDA cores." not in complete["final_text"]
    assert complete["reasoning_chars"] > 0
