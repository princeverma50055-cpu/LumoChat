"""Phase 9 backend integration & external-provider removal tests for LUMO Pro."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.ai.lumo_adapter import (
    OFFICIAL_MODEL_ID,
    LumoBackendInferenceAdapter,
    LumoInferenceUnavailableError,
)
from app.ai.model_fallback_router import (
    ALLOWED_PUBLIC_MODES,
    call_provider_model,
    execute_mode_with_fallback,
)
from app.ai.registry import (
    OFFICIAL_LUMO_MODEL_IDS,
    _validate_self_hosted_url,
    model_registry,
)
from app.rag.embedder import EmbeddingNotConfiguredError, LocalEmbeddingGenerator


def test_registry_exposes_only_lumo_pro_and_blocks_external_hosts() -> None:
    assert OFFICIAL_LUMO_MODEL_IDS == ("lumo-pro",)
    assert [m.slug for m in model_registry.list_models()] == ["lumo-pro"]
    assert model_registry.get_default_model().slug == "lumo-pro"

    # Legacy multi-tier slugs MUST be rejected cleanly
    for obsolete in ("lumo-lite", "lumo-pro-ultra", "lumo-argon-ultra", "lumo-7b-instruct"):
        with pytest.raises(ValueError, match="Unsupported model"):
            model_registry.get_model(obsolete)

    # All external AI providers (including NVIDIA NIM & Cloudflare) MUST be blocked
    for forbidden_url in (
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "https://api.openai.com/v1/chat/completions",
        "https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent",
        "https://api.anthropic.com/v1/messages",
        "https://api.groq.com/openai/v1/chat/completions",
        "https://openrouter.ai/api/v1/chat/completions",
        "https://api.cloudflare.com/client/v4/accounts/abc/ai/run/model",
        "https://text.pollinations.ai/",
    ):
        assert _validate_self_hosted_url(forbidden_url) is False

    # Self-hosted internal URL is permitted
    assert _validate_self_hosted_url("http://127.0.0.1:8080/v1") is True


@pytest.mark.asyncio
async def test_fallback_router_blocks_external_providers_and_reports_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LUMO_PRO_CHECKPOINT_PATH", raising=False)
    assert ALLOWED_PUBLIC_MODES == ("lumo-pro",)

    # Direct external provider call is blocked with 403
    for prov in ("groq", "openai", "gemini", "nvidia", "openrouter", "cloudflare"):
        text, code, err = await call_provider_model(
            provider=prov,
            model_id="some-external-model",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert text is None
        assert code == 403
        assert "EXTERNAL_PROVIDER_DISABLED" in err

    # Unconfigured lumo-pro returns honest error instead of fabricating an answer
    res = await execute_mode_with_fallback(
        mode_slug="lumo-pro",
        user_id="test-user",
        messages=[{"role": "user", "content": "Hello"}],
    )
    assert res["ok"] is False
    assert res["status_code"] == 503
    assert res["error_code"] in {"MODEL_NOT_CONFIGURED", "INFERENCE_SERVER_UNAVAILABLE"}


@pytest.mark.asyncio
async def test_embedder_blocks_external_providers_and_reports_honestly() -> None:
    unconf = LocalEmbeddingGenerator(base_url="")
    assert unconf.get_status()["status_code"] == "EMBEDDING_NOT_CONFIGURED"
    with pytest.raises(EmbeddingNotConfiguredError, match="EMBEDDING_NOT_CONFIGURED"):
        await unconf.embed_texts(["hello"])

    external = LocalEmbeddingGenerator(base_url="https://api.openai.com/v1")
    assert external.get_status()["status_code"] == "EXTERNAL_EMBEDDING_PROVIDER_BLOCKED"
    with pytest.raises(EmbeddingNotConfiguredError, match="EXTERNAL_EMBEDDING_PROVIDER_BLOCKED"):
        await external.embed_texts(["hello"])


@pytest.mark.asyncio
async def test_adapter_real_local_checkpoint_generate_and_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from lumo_foundation.checkpointing import LumoCheckpointManager
    from lumo_foundation.model import LumoProForCausalLM, get_preset_config
    from lumo_foundation.tokenizer import (
        LumoTokenizer,
        TokenizerTrainingConfig,
        train_lumo_tokenizer,
    )
    from lumo_foundation.training import (
        TrainingConfig,
        build_adamw_optimizer,
        create_warmup_cosine_scheduler,
        seed_everything,
    )

    # 1. Build real local tiny checkpoint + tokenizer
    corpus = tmp_path / "backend_test.jsonl"
    corpus.write_text(
        "\n".join(json.dumps({"text": "LUMO Pro self-hosted backend inference test."}) for _ in range(12)) + "\n",
        encoding="utf-8",
    )
    tok_dir = tmp_path / "tokenizer"
    train_lumo_tokenizer(
        corpus_paths=[corpus],
        output_dir=tok_dir,
        config=TokenizerTrainingConfig(tokenizer_version="lumo-bpe-be", vocab_size=320, min_frequency=2),
    )
    tok = LumoTokenizer.load(tok_dir, verify_checksums=True)

    seed_everything(42, deterministic=True)
    cfg = get_preset_config("tiny-cpu", vocab_size=tok.vocab_size)
    model = LumoProForCausalLM(cfg)
    tcfg = TrainingConfig(max_steps=4, warmup_steps=1, allow_cpu_training=True)
    opt = build_adamw_optimizer(model, tcfg, torch.device("cpu"))
    sched = create_warmup_cosine_scheduler(opt, warmup_steps=1, total_steps=4, min_lr_ratio=0.1)

    mgr = LumoCheckpointManager(tmp_path / "ckpts")
    mgr.save_checkpoint(
        model=model,
        optimizer=opt,
        scheduler=sched,
        global_step=2,
        epoch=0,
        best_val_loss=4.1,
        is_best=True,
        metadata={"tokenizer_version": tok.tokenizer_version, "tokenizer_sha256": tok.master_sha256},
    )
    export_dir = mgr.export_inference_checkpoint("best", tmp_path / "export", tokenizer_dir=tok_dir)

    # 2. Verify adapter loads locally and serves both generate() & generate_stream()
    monkeypatch.setenv("LUMO_PRO_CHECKPOINT_PATH", str(export_dir))
    monkeypatch.setenv("LUMO_PRO_DEVICE", "cpu")
    adapter = LumoBackendInferenceAdapter()

    loaded_status = adapter.load_model()
    assert loaded_status["available"] is True
    assert loaded_status["status_code"] == "MODEL_READY"

    text, metrics = await adapter.generate(
        messages=[{"role": "user", "content": "Hello LUMO Pro"}],
        request_id="req-sync-1",
        max_tokens=8,
        temperature=0.0,
    )
    assert isinstance(text, str)
    assert metrics.model_slug == OFFICIAL_MODEL_ID
    assert metrics.provider_type == "local_lumo_foundation"
    assert metrics.prompt_tokens > 0

    events = []
    async for ev in adapter.generate_stream(
        messages=[{"role": "user", "content": "Hello LUMO Pro"}],
        request_id="req-stream-1",
        max_tokens=8,
        temperature=0.0,
    ):
        events.append(ev)
    assert any(e["event"] == "done" for e in events)

    # Unloading cleanly returns unavailable status on next call without auto-fabricating
    adapter.unload_model()
    monkeypatch.delenv("LUMO_PRO_CHECKPOINT_PATH", raising=False)
    with pytest.raises(LumoInferenceUnavailableError) as exc_info:
        await adapter.generate(messages=[{"role": "user", "content": "hi"}], request_id="req-fail")
    assert exc_info.value.status_code == "MODEL_NOT_CONFIGURED"
