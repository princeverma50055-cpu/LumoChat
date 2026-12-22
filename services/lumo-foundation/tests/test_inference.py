"""Comprehensive tests for LUMO Pro's self-hosted local inference engine."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
import torch

from lumo_foundation.checkpointing import LumoCheckpointManager
from lumo_foundation.inference import (
    GenerationConfig,
    InferenceError,
    InferenceStatusCode,
    LumoInferenceConfig,
    LumoInferenceEngine,
    StopSequenceBuffer,
)
from lumo_foundation.model import LumoProForCausalLM, get_preset_config
from lumo_foundation.tokenizer import (
    ChatMessage,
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


@pytest.fixture()
def exported_tiny_bundle(tmp_path: Path) -> tuple[Path, Path]:
    corpus = tmp_path / "inf_corpus.jsonl"
    rows = [
        {"text": "LUMO Pro runs local inference completely offline without external AI APIs."},
        {"text": "भारत में हिंदी और हिंग्लिश दोनों में तेज़ लोकल एआई मॉडल चल रहा है।"},
        {"text": "STOP_HERE end of response marker for testing stop sequences cleanly."},
    ] * 10
    corpus.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    tok_dir = tmp_path / "tokenizer"
    train_lumo_tokenizer(
        corpus_paths=[corpus],
        output_dir=tok_dir,
        config=TokenizerTrainingConfig(
            tokenizer_version="lumo-bpe-inf-test",
            vocab_size=384,
            min_frequency=2,
        ),
    )
    tokenizer = LumoTokenizer.load(tok_dir, verify_checksums=True)

    seed_everything(42, deterministic=True)
    cfg = get_preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size)
    model = LumoProForCausalLM(cfg)
    tcfg = TrainingConfig(max_steps=4, warmup_steps=1, allow_cpu_training=True)
    opt = build_adamw_optimizer(model, tcfg, torch.device("cpu"))
    sched = create_warmup_cosine_scheduler(opt, warmup_steps=1, total_steps=4, min_lr_ratio=0.1)

    mgr = LumoCheckpointManager(tmp_path / "ckpts")
    mgr.save_checkpoint(
        model=model,
        optimizer=opt,
        scheduler=sched,
        global_step=3,
        epoch=0,
        best_val_loss=4.2,
        is_best=True,
        metadata={
            "tokenizer_version": tokenizer.tokenizer_version,
            "tokenizer_sha256": tokenizer.master_sha256,
        },
    )

    export_dir = mgr.export_inference_checkpoint(
        source_target="best",
        export_dir=tmp_path / "export_v1",
        tokenizer_dir=tok_dir,
    )
    return export_dir, tok_dir


def test_honest_unavailability_status_codes(tmp_path: Path) -> None:
    # 1. Unconfigured engine -> MODEL_NOT_CONFIGURED
    unconfigured = LumoInferenceEngine()
    st = unconfigured.get_model_status()
    assert st.available is False
    assert st.status_code == InferenceStatusCode.MODEL_NOT_CONFIGURED.value
    with pytest.raises(InferenceError) as exc_info:
        unconfigured.generate(prompt="Hello")
    assert exc_info.value.status_code == InferenceStatusCode.MODEL_NOT_CONFIGURED

    # 2. Missing checkpoint directory -> MODEL_CHECKPOINT_NOT_FOUND
    missing = LumoInferenceEngine(
        LumoInferenceConfig(checkpoint_path=str(tmp_path / "does_not_exist"))
    )
    with pytest.raises(InferenceError) as exc_missing:
        missing.load_model()
    assert exc_missing.value.status_code == InferenceStatusCode.MODEL_CHECKPOINT_NOT_FOUND

    # 3. Initialized-only (untrained) checkpoint -> MODEL_NOT_TRAINED
    untrained_dir = tmp_path / "step_0"
    untrained_dir.mkdir()
    (untrained_dir / "init_manifest.json").write_text('{"status": "INITIALIZED_UNTRAINED"}\n', encoding="utf-8")
    untrained = LumoInferenceEngine(LumoInferenceConfig(checkpoint_path=str(untrained_dir)))
    with pytest.raises(InferenceError) as exc_untrained:
        untrained.load_model()
    assert exc_untrained.value.status_code == InferenceStatusCode.MODEL_NOT_TRAINED


def test_baseline_vs_kv_cache_parity_and_max_length(exported_tiny_bundle: tuple[Path, Path]) -> None:
    export_dir, _ = exported_tiny_bundle
    engine = LumoInferenceEngine(
        LumoInferenceConfig(checkpoint_path=str(export_dir), device="cpu", dtype="float32")
    )
    status = engine.load_model()
    assert status.available is True
    assert status.status_code == InferenceStatusCode.MODEL_READY.value

    meta = engine.get_model_metadata()
    assert meta.model_id == "lumo-pro"
    assert meta.parameter_count is not None and meta.parameter_count > 0
    assert meta.tokenizer_version == "lumo-bpe-inf-test"

    # Greedy generation MUST match token-for-token between baseline full-forward and KV cache
    res_base = engine.generate(
        prompt="LUMO Pro runs local inference",
        generation_config=GenerationConfig(
            max_new_tokens=12, temperature=0.0, repetition_penalty=1.0, use_kv_cache=False
        ),
    )
    res_kv = engine.generate(
        prompt="LUMO Pro runs local inference",
        generation_config=GenerationConfig(
            max_new_tokens=12, temperature=0.0, repetition_penalty=1.0, use_kv_cache=True
        ),
    )
    assert res_base.token_ids == res_kv.token_ids
    assert res_base.text == res_kv.text
    assert res_kv.completion_tokens <= 12
    assert res_kv.total_tokens == res_kv.prompt_tokens + res_kv.completion_tokens

    # Unload cleanly resets availability
    after_unload = engine.unload_model()
    assert after_unload.available is False
    assert after_unload.loaded is False


def test_stop_sequence_buffer_streaming_and_cancellation(exported_tiny_bundle: tuple[Path, Path]) -> None:
    # 1. StopSequenceBuffer holds back partial matches cleanly
    buf = StopSequenceBuffer(["<END>"])
    out1, hit1 = buf.push("Hello <EN")
    assert out1 == "Hello " and hit1 is None
    out2, hit2 = buf.push("D> trailing")
    assert out2 == "" and hit2 == "<END>"

    # 2. Live streaming matches synchronous greedy generation
    export_dir, _ = exported_tiny_bundle
    engine = LumoInferenceEngine(
        LumoInferenceConfig(checkpoint_path=str(export_dir), device="cpu", dtype="float32")
    )
    engine.load_model()

    msgs = [
        ChatMessage(role="system", content="You are LUMO Pro."),
        ChatMessage(role="user", content="भारत में एआई"),
    ]
    sync_res = engine.generate(
        messages=msgs,
        generation_config=GenerationConfig(max_new_tokens=14, temperature=0.0, repetition_penalty=1.0),
    )
    chunks = list(
        engine.generate_stream(
            messages=msgs,
            generation_config=GenerationConfig(max_new_tokens=14, temperature=0.0, repetition_penalty=1.0),
        )
    )
    assert len(chunks) >= 1
    assert chunks[-1].done is True
    streamed_text = "".join(c.delta for c in chunks)
    assert streamed_text == sync_res.text

    # 3. Pre-set cancellation stops immediately
    cancel = threading.Event()
    cancel.set()
    cancelled_res = engine.generate(
        prompt="Cancel me immediately",
        generation_config=GenerationConfig(max_new_tokens=20, temperature=0.0),
        cancel_event=cancel,
    )
    assert cancelled_res.finish_reason == "cancelled"
    assert cancelled_res.completion_tokens == 0

    # 4. Context window overflow raises ValueError honestly
    huge_prompt = "LUMO " * 400  # Exceeds tiny-cpu max_position_embeddings=256
    with pytest.raises(ValueError, match="exceeds model context window"):
        engine.generate(prompt=huge_prompt, generation_config=GenerationConfig(max_new_tokens=8))


def test_eos_respected_during_generation(exported_tiny_bundle: tuple[Path, Path]) -> None:
    export_dir, _ = exported_tiny_bundle
    engine = LumoInferenceEngine(
        LumoInferenceConfig(checkpoint_path=str(export_dir), device="cpu", dtype="float32")
    )
    engine.load_model()
    assert engine._model is not None and engine._tokenizer is not None

    # Force EOS token to have overwhelmingly highest bias via a temporary hook on lm_head
    eos_id = engine._tokenizer.eos_token_id

    def _force_eos_hook(_mod: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
        modified = out.clone()
        modified[..., :] = -1e4
        modified[..., eos_id] = 1e4
        return modified

    handle = engine._model.lm_head.register_forward_hook(_force_eos_hook)
    try:
        res = engine.generate(
            prompt="Test EOS stop",
            generation_config=GenerationConfig(max_new_tokens=15, temperature=0.0, repetition_penalty=1.0),
        )
        assert res.finish_reason == "eos"
        assert res.completion_tokens == 0
    finally:
        handle.remove()
