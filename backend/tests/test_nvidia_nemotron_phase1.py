from __future__ import annotations

import json
import pytest

from app.ai.client import AIInferenceClient, redact_secrets
from app.ai.registry import ModelRegistry, NVIDIA_DEFAULT_BASE_URL, NVIDIA_DEFAULT_MODEL_ID
from backend.app.core.contracts import (
    InferenceBackendType,
    InferenceRequestContract,
    InferenceResponseContract,
)


def test_four_official_tiers_share_nemotron_with_exact_token_policies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NVIDIA_ARGON_MAX_TOKENS", raising=False)
    reg = ModelRegistry()

    lite = reg.get_model("lumo-lite")
    pro = reg.get_model("lumo-pro")
    pro_ultra = reg.get_model("lumo-pro-ultra")
    argon = reg.get_model("lumo-argon-ultra")

    for m in (lite, pro, pro_ultra, argon):
        assert m.provider_type == "nvidia_nim"
        assert m.resolve_upstream_model() == NVIDIA_DEFAULT_MODEL_ID
        assert m.default_temperature == 1.0
        assert m.default_top_p == 0.95
        assert m.enable_thinking is True

    assert lite.resolve_max_tokens() == 4096
    assert lite.resolve_max_tokens(8192) == 4096
    assert lite.target_lines == 60

    assert pro.resolve_max_tokens() == 16384
    assert pro.resolve_max_tokens(32768) == 16384
    assert pro.target_lines == 1500

    assert pro_ultra.resolve_max_tokens() == 32768
    assert pro_ultra.resolve_max_tokens(32768) == 32768
    assert pro_ultra.target_lines == 5000

    assert argon.enforce_tier_output_cap is False
    assert argon.unlimited_product_mode is True
    assert argon.supports_chunk_continuation is True
    assert argon.resolve_max_tokens() is None


def test_nvidia_payload_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_key = "nvapi-TestSecretKey1234567890abcdef"
    monkeypatch.setenv("NVIDIA_API_KEY", fake_key)
    monkeypatch.setenv("NVIDIA_API_BASE_URL", NVIDIA_DEFAULT_BASE_URL)
    monkeypatch.setenv("NVIDIA_MODEL_ID", NVIDIA_DEFAULT_MODEL_ID)

    client = AIInferenceClient()
    assert client.is_configured() is True
    assert client.resolve_backend_type() == InferenceBackendType.NVIDIA_NIM

    health = client.check_health()
    assert health["healthy"] is True
    assert health["backend"] == "nvidia_nim"
    assert fake_key not in json.dumps(health)

    headers = client._build_request_headers(InferenceBackendType.NVIDIA_NIM, stream=True)
    assert headers["Authorization"] == f"Bearer {fake_key}"

    payload_lite = client._build_chat_payload(
        backend=InferenceBackendType.NVIDIA_NIM,
        model_id="lumo-lite",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=512,
        temperature=1.0,
        top_p=0.95,
        stream=True,
        enable_thinking=True,
    )
    assert payload_lite["model"] == NVIDIA_DEFAULT_MODEL_ID
    assert payload_lite["max_tokens"] == 512
    assert payload_lite["temperature"] == 1.0
    assert payload_lite["top_p"] == 0.95
    assert payload_lite["chat_template_kwargs"] == {"enable_thinking": True}

    payload_argon = client._build_chat_payload(
        backend=InferenceBackendType.NVIDIA_NIM,
        model_id="lumo-argon-ultra",
        messages=[{"role": "user", "content": "Write a compiler"}],
        max_tokens=None,
        temperature=1.0,
        top_p=0.95,
        stream=True,
        enable_thinking=True,
    )
    assert "max_tokens" not in payload_argon

    scrubbed = redact_secrets(f"Upstream error using {fake_key}", [fake_key])
    assert fake_key not in scrubbed
    assert "REDACTED" in scrubbed


@pytest.mark.asyncio
async def test_stream_events_separates_reasoning_from_final_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-TestKeyForStreamEvents123456")
    reg = ModelRegistry()
    client = AIInferenceClient()

    def fake_transport(req: InferenceRequestContract) -> InferenceResponseContract:
        return InferenceResponseContract(
            request_id=req.request_id,
            model_id=req.model_id,
            backend=InferenceBackendType.NVIDIA_NIM,
            content="Final GPU limerick.",
            reasoning_content="Internal chain of thought step 1.",
            prompt_tokens=12,
            completion_tokens=6,
            total_tokens=18,
            finish_reason="stop",
        )

    client._test_transport = fake_transport
    pro = reg.get_model("lumo-pro")

    events = [
        evt async for evt in client.stream_chat_events(pro, [{"role": "user", "content": "Limerick"}])
    ]
    assert "".join(e["delta"] for e in events if e["type"] == "reasoning") == "Internal chain of thought step 1."
    assert "".join(e["delta"] for e in events if e["type"] == "content") == "Final GPU limerick."

    compat_chunks = [
        tok async for tok in client.stream_chat_completion(pro, [{"role": "user", "content": "Limerick"}])
    ]
    assert "".join(compat_chunks) == "Final GPU limerick."
    assert "Internal chain" not in "".join(compat_chunks)
