"""Real PyTorch pretraining, optimizer, scheduler, and hardware preflight tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from lumo_foundation.data import (
    CleaningConfig,
    DatasetMixtureConfig,
    DatasetSourceSpec,
    PreparationConfig,
    create_pretraining_dataloaders,
    prepare_tokenized_corpus,
)
from lumo_foundation.hardware import detect_hardware, evaluate_training_preflight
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


def test_hardware_preflight_honest_reporting(tmp_path: Path) -> None:
    hw = detect_hardware(storage_path=tmp_path)
    assert hw.cpu_cores_logical >= 1
    assert hw.disk_free_gb > 0.0
    assert "fp32" in hw.supported_precisions

    tiny_cfg = get_preset_config("tiny-cpu")
    tiny_report = evaluate_training_preflight(
        model_config=tiny_cfg,
        batch_size=2,
        seq_len=32,
        precision="fp32",
        storage_path=tmp_path,
    )
    assert tiny_report.passed is True
    assert tiny_report.estimated_model_params == tiny_cfg.estimate_parameter_count()

    # On CPU-only hosts, requesting 50m without --allow-cpu-training MUST block honestly
    if not hw.cuda_available:
        cfg_50m = get_preset_config("50m")
        blocked = evaluate_training_preflight(
            model_config=cfg_50m,
            batch_size=2,
            seq_len=128,
            precision="fp32",
            storage_path=tmp_path,
            allow_cpu_training=False,
        )
        assert blocked.passed is False
        assert any("CUDA GPU" in issue for issue in blocked.blocking_issues)


def test_optimizer_param_groups_and_scheduler() -> None:
    cfg = get_preset_config("tiny-cpu")
    model = LumoProForCausalLM(cfg)
    train_cfg = TrainingConfig(
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=4,
        max_steps=20,
        weight_decay=0.1,
    )
    opt = build_adamw_optimizer(model, train_cfg, torch.device("cpu"))
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.1)
    assert opt.param_groups[1]["weight_decay"] == pytest.approx(0.0)
    assert len(opt.param_groups[0]["params"]) > 0
    assert len(opt.param_groups[1]["params"]) > 0

    sched = create_warmup_cosine_scheduler(
        optimizer=opt,
        warmup_steps=4,
        total_steps=20,
        min_lr_ratio=0.1,
    )
    lrs: list[float] = []
    for _ in range(20):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    # Warmup increases LR monotonically up to peak, then cosine decays toward min_lr
    assert lrs[0] < lrs[3]
    assert lrs[3] == pytest.approx(1e-3, rel=1e-4)
    assert lrs[-1] < lrs[3]
    assert lrs[-1] >= 1e-4 - 1e-6


def test_real_tiny_pretraining_updates_weights_and_reduces_loss(tmp_path: Path) -> None:
    # 1. Build a small approved corpus with structured repeating patterns so a tiny model can genuinely learn
    raw_file = tmp_path / "tiny_train_corpus.jsonl"
    records = [
        {
            "text": (
                f"Example {i}: LUMO Pro is an independent PyTorch causal Transformer. "
                "It uses RMSNorm, RoPE, Grouped-Query Attention, and SwiGLU layers. "
                "भारत में एआई शिक्षा के लिए स्वतंत्र मॉडल बनाया जा रहा है।"
            )
        }
        for i in range(40)
    ]
    raw_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    # 2. Train scratch tokenizer
    tok_dir = tmp_path / "tokenizer"
    train_lumo_tokenizer(
        corpus_paths=[raw_file],
        output_dir=tok_dir,
        config=TokenizerTrainingConfig(
            tokenizer_version="lumo-bpe-train-test",
            vocab_size=384,
            min_frequency=2,
        ),
    )
    tokenizer = LumoTokenizer.load(tok_dir, verify_checksums=True)

    # 3. Prepare tokenized memmap shards
    spec = DatasetSourceSpec(
        source_name="tiny_test_corpus",
        origin="local://pytest",
        license="MIT",
        permission_status="approved",
        language="multilingual",
        category="educational",
        collection_date="2026-12-22",
        file_path=str(raw_file),
    )
    prep_cfg = PreparationConfig(
        mixture=DatasetMixtureConfig(seed=42, train_ratio=0.80, val_ratio=0.15, test_ratio=0.05),
        cleaning=CleaningConfig(min_chars=20),
        enable_near_dedup=False,
    )
    summary = prepare_tokenized_corpus(
        source_specs=[spec],
        tokenizer=tokenizer,
        processed_dir=tmp_path / "processed",
        tokenized_dir=tmp_path / "tokenized",
        config=prep_cfg,
    )

    train_loader, val_loader = create_pretraining_dataloaders(
        tokenized_dir=summary.tokenized_dir,
        seq_len=32,
        batch_size=2,
        seed=42,
    )
    assert val_loader is not None

    # 4. Initialize tiny model from scratch and snapshot initial weights
    seed_everything(42, deterministic=True)
    model_cfg = get_preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size)
    model = LumoProForCausalLM(model_cfg)
    before_embed = model.embed_tokens.weight.detach().clone()
    before_qproj = model.layers[0].self_attn.q_proj.weight.detach().clone()

    # 5. Run real PyTorch pretraining for 18 optimizer steps
    out_dir = tmp_path / "run_001"
    tcfg = TrainingConfig(
        run_name="pytest-tiny-real-pretrain",
        seed=42,
        deterministic=True,
        model_preset="tiny-cpu",
        tokenizer_dir=str(tok_dir),
        tokenized_dir=str(summary.tokenized_dir),
        output_dir=str(out_dir),
        seq_len=32,
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=3,
        max_grad_norm=1.0,
        max_steps=18,
        eval_interval=9,
        checkpoint_interval=9,
        precision="fp32",
        allow_cpu_training=True,
    )

    trainer = LumoPretrainer(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        config=tcfg,
        dataset_manifest_hash="test-manifest-sha256",
    )
    report = trainer.train()

    # 6. Verify real training occurred
    assert report.status == "COMPLETED"
    assert report.global_step == 18
    assert report.total_tokens_seen > 0
    assert report.initial_train_loss is not None and report.final_train_loss is not None
    assert report.final_train_loss < report.initial_train_loss
    assert report.best_val_loss is not None and report.best_val_loss > 0.0
    assert (out_dir / "metrics.jsonl").is_file()
    assert (out_dir / "training_report.json").is_file()

    # Verify optimizer genuinely mutated weights
    assert not torch.equal(before_embed, model.embed_tokens.weight.detach().cpu())
    assert not torch.equal(before_qproj, model.layers[0].self_attn.q_proj.weight.detach().cpu())

    # Verify gradient clipping and LR progression recorded in step history
    assert len(trainer.tracker.step_history) == 18
    assert trainer.tracker.step_history[0].learning_rate < trainer.tracker.step_history[2].learning_rate
    assert all(m.grad_norm > 0.0 for m in trainer.tracker.step_history)
