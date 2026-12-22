"""Real tensor checkpointing, integrity verification, retention, and interrupted-resume tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from lumo_foundation.checkpointing import (
    CheckpointIntegrityError,
    LumoCheckpointManager,
    verify_checkpoint_directory,
)
from lumo_foundation.data import (
    CleaningConfig,
    DatasetMixtureConfig,
    DatasetSourceSpec,
    PreparationConfig,
    create_pretraining_dataloaders,
    prepare_tokenized_corpus,
)
from lumo_foundation.model import LumoProForCausalLM, get_preset_config
from lumo_foundation.tokenizer import (
    LumoTokenizer,
    TokenizerTrainingConfig,
    train_lumo_tokenizer,
)
from lumo_foundation.training import (
    LumoPretrainer,
    TrainingConfig,
    build_adamw_optimizer,
    create_warmup_cosine_scheduler,
    seed_everything,
)


def _prepare_tiny_training_env(tmp_path: Path) -> tuple[LumoTokenizer, Path, Path]:
    raw_file = tmp_path / "ckpt_corpus.jsonl"
    rows = [
        {
            "text": (
                f"Document {i}: LUMO Pro saves authentic safetensors checkpoints with SHA-256 "
                "integrity verification and resumes interrupted training safely."
            )
        }
        for i in range(36)
    ]
    raw_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    tok_dir = tmp_path / "tokenizer"
    train_lumo_tokenizer(
        corpus_paths=[raw_file],
        output_dir=tok_dir,
        config=TokenizerTrainingConfig(
            tokenizer_version="lumo-bpe-ckpt-test",
            vocab_size=384,
            min_frequency=2,
        ),
    )
    tokenizer = LumoTokenizer.load(tok_dir, verify_checksums=True)

    spec = DatasetSourceSpec(
        source_name="ckpt_test_src",
        origin="local://pytest",
        license="MIT",
        permission_status="approved",
        language="english",
        category="educational",
        collection_date="2026-12-22",
        file_path=str(raw_file),
    )
    summary = prepare_tokenized_corpus(
        source_specs=[spec],
        tokenizer=tokenizer,
        processed_dir=tmp_path / "processed",
        tokenized_dir=tmp_path / "tokenized",
        config=PreparationConfig(
            mixture=DatasetMixtureConfig(seed=42, train_ratio=0.80, val_ratio=0.15, test_ratio=0.05),
            cleaning=CleaningConfig(min_chars=20),
            enable_near_dedup=False,
        ),
    )
    return tokenizer, tok_dir, summary.tokenized_dir


def test_atomic_save_reload_retention_and_stale_tmp_recovery(tmp_path: Path) -> None:
    seed_everything(42, deterministic=True)
    cfg = get_preset_config("tiny-cpu")
    model = LumoProForCausalLM(cfg)
    tcfg = TrainingConfig(max_steps=10, warmup_steps=2, allow_cpu_training=True)
    opt = build_adamw_optimizer(model, tcfg, torch.device("cpu"))
    sched = create_warmup_cosine_scheduler(opt, warmup_steps=2, total_steps=10, min_lr_ratio=0.1)

    ckpt_root = tmp_path / "artifacts" / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    # Simulate an interrupted write left over from a crash
    stale_tmp = ckpt_root / ".tmp-step-00000001-deadbeef"
    stale_tmp.mkdir()
    (stale_tmp / "partial.bin").write_bytes(b"corrupt")

    mgr = LumoCheckpointManager(ckpt_root, max_keep_last=2)
    assert not stale_tmp.exists()

    # Save 4 checkpoints; step 1 is best, step 4 is latest -> steps 1, 3, 4 must survive retention
    for step, val_loss, is_best in [
        (1, 2.50, True),
        (2, 2.80, False),
        (3, 2.70, False),
        (4, 2.65, False),
    ]:
        mgr.save_checkpoint(
            model=model,
            optimizer=opt,
            scheduler=sched,
            global_step=step,
            epoch=0,
            best_val_loss=val_loss if is_best else 2.50,
            is_best=is_best,
            metadata={"tokenizer_version": "v1", "tokenizer_sha256": "abc", "total_tokens_seen": step * 64},
        )

    assert (ckpt_root / "step-00000001").is_dir()  # Protected as best
    assert not (ckpt_root / "step-00000002").exists()  # Pruned by retention
    assert (ckpt_root / "step-00000003").is_dir()  # Kept in last 2
    assert (ckpt_root / "step-00000004").is_dir()  # Protected as latest

    # Verify fresh model reloads identical tensors & tied weights
    fresh = LumoProForCausalLM(cfg)
    assert not torch.equal(fresh.embed_tokens.weight, model.embed_tokens.weight)

    restored = mgr.load_checkpoint("best", model=fresh)
    assert restored["global_step"] == 1
    assert fresh.lm_head.weight.data_ptr() == fresh.embed_tokens.weight.data_ptr()
    for p_orig, p_loaded in zip(model.parameters(), fresh.parameters(), strict=True):
        assert torch.equal(p_orig, p_loaded)

    # Verify inference-only export bundle
    export_dir = mgr.export_inference_checkpoint("best", tmp_path / "exports" / "v1")
    ev = verify_checkpoint_directory(export_dir, require_training_state=False)
    assert ev.valid is True
    assert ev.checkpoint_type == "inference_export"
    assert not (export_dir / "training_state.pt").exists()


def test_tamper_and_corruption_rejection(tmp_path: Path) -> None:
    cfg = get_preset_config("tiny-cpu")
    model = LumoProForCausalLM(cfg)
    tcfg = TrainingConfig(max_steps=5, warmup_steps=1, allow_cpu_training=True)
    opt = build_adamw_optimizer(model, tcfg, torch.device("cpu"))
    sched = create_warmup_cosine_scheduler(opt, warmup_steps=1, total_steps=5, min_lr_ratio=0.1)

    mgr = LumoCheckpointManager(tmp_path / "ckpts")
    ckpt_dir = mgr.save_checkpoint(
        model=model,
        optimizer=opt,
        scheduler=sched,
        global_step=1,
        epoch=0,
        best_val_loss=3.1,
        is_best=True,
        metadata={"tokenizer_version": "v1"},
    )

    # 1. Valid checkpoint passes
    res = verify_checkpoint_directory(ckpt_dir, require_training_state=True)
    assert res.valid is True

    # 2. Tampering with model.safetensors bytes MUST fail SHA-256 check
    weights_file = ckpt_dir / "model.safetensors"
    orig_bytes = weights_file.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-1] ^= 0xFF
    weights_file.write_bytes(bytes(tampered))

    with pytest.raises(CheckpointIntegrityError, match="SHA-256 mismatch"):
        verify_checkpoint_directory(ckpt_dir)

    # Restore valid bytes and verify NaN tensor rejection even if checksums were recomputed
    weights_file.write_bytes(orig_bytes)
    tensors = load_file(str(weights_file))
    first_key = next(iter(tensors))
    tensors[first_key] = tensors[first_key].clone()
    tensors[first_key].view(-1)[0] = float("nan")
    save_file(tensors, str(weights_file))

    # Recompute checksum to test tensor-level NaN guard specifically
    from lumo_foundation.checkpointing.verify import compute_file_sha256, compute_master_sha256

    cs_path = ckpt_dir / "checksums.sha256.json"
    cs_doc = json.loads(cs_path.read_text(encoding="utf-8"))
    cs_doc["files"]["model.safetensors"] = compute_file_sha256(weights_file)
    cs_doc["master_sha256"] = compute_master_sha256(cs_doc["files"])
    cs_path.write_text(json.dumps(cs_doc, indent=2), encoding="utf-8")

    with pytest.raises(CheckpointIntegrityError, match="Non-finite"):
        verify_checkpoint_directory(ckpt_dir, check_tensor_finiteness=True)


def test_interrupted_training_recovery_and_resume(tmp_path: Path) -> None:
    tokenizer, tok_dir, tokenized_dir = _prepare_tiny_training_env(tmp_path)
    train_loader, val_loader = create_pretraining_dataloaders(
        tokenized_dir=tokenized_dir, seq_len=32, batch_size=2, seed=42
    )
    model_cfg = get_preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size)
    run_dir = tmp_path / "run_resume"
    mgr = LumoCheckpointManager(run_dir / "checkpoints", max_keep_last=3)

    # Phase A: Train for 5 steps (simulating interruption at step 5)
    seed_everything(42, deterministic=True)
    model_a = LumoProForCausalLM(model_cfg)
    cfg_a = TrainingConfig(
        run_name="resume-test",
        seed=42,
        deterministic=True,
        model_preset="tiny-cpu",
        tokenizer_dir=str(tok_dir),
        tokenized_dir=str(tokenized_dir),
        output_dir=str(run_dir),
        seq_len=32,
        batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=2e-3,
        min_learning_rate=2e-4,
        warmup_steps=2,
        max_steps=5,
        eval_interval=5,
        checkpoint_interval=5,
        precision="fp32",
        allow_cpu_training=True,
    )
    trainer_a = LumoPretrainer(
        model=model_a,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg_a,
        checkpoint_manager=mgr,
    )
    report_a = trainer_a.train()
    assert report_a.global_step == 5
    step5_weights = model_a.embed_tokens.weight.detach().clone()

    # Phase B: Brand-new model & trainer instance resuming from 'latest' up to step 10
    model_b = LumoProForCausalLM(model_cfg)
    cfg_b = TrainingConfig(**{**cfg_a.to_dict(), "max_steps": 10})
    trainer_b = LumoPretrainer(
        model=model_b,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg_b,
        checkpoint_manager=mgr,
    )
    report_b = trainer_b.train(resume_from="latest")

    assert report_b.global_step == 10
    assert report_b.step_history_count == 5  # Executed steps 6..10 only
    assert report_b.total_tokens_seen > report_a.total_tokens_seen
    assert not torch.equal(step5_weights, model_b.embed_tokens.weight.detach().cpu())
    assert (run_dir / "checkpoints" / "step-00000010" / "model.safetensors").is_file()
