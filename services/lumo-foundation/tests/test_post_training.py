"""Real PyTorch tests for LUMO Pro post-training: provenance, SFT packing, and DPO."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from lumo_foundation.checkpointing import (
    LumoCheckpointManager,
    verify_checkpoint_directory,
)
from lumo_foundation.model import LumoProForCausalLM, get_preset_config
from lumo_foundation.post_training import (
    DPOConfig,
    LumoDPOTrainer,
    LumoSFTDataset,
    LumoSFTTrainer,
    PostTrainingDatasetProvenance,
    PostTrainingPolicyError,
    SFTConfig,
    compute_dpo_loss,
    compute_masked_sequence_logps,
    load_preference_examples,
    load_sft_conversations,
    validate_post_training_provenance,
)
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


def _create_base_checkpoint_and_tokenizer(tmp_path: Path) -> tuple[LumoTokenizer, Path, Path]:
    corpus = tmp_path / "seed_corpus.jsonl"
    lines = [
        {"text": "You are LUMO Pro. Answer clearly in Hindi, Hinglish, and English."},
        {"text": "User asks math, coding, and science questions. Assistant answers step by step."},
        {"text": "2 + 2 = 4. Python function def add(a, b): return a + b. भारत की राजधानी नई दिल्ली है।"},
    ] * 10
    corpus.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n", encoding="utf-8")

    tok_dir = tmp_path / "tokenizer"
    train_lumo_tokenizer(
        corpus_paths=[corpus],
        output_dir=tok_dir,
        config=TokenizerTrainingConfig(
            tokenizer_version="lumo-bpe-pt-test",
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

    base_mgr = LumoCheckpointManager(tmp_path / "base_ckpts")
    base_ckpt = base_mgr.save_checkpoint(
        model=model,
        optimizer=opt,
        scheduler=sched,
        global_step=1,
        epoch=0,
        best_val_loss=4.5,
        is_best=True,
        metadata={
            "tokenizer_version": tokenizer.tokenizer_version,
            "tokenizer_sha256": tokenizer.master_sha256,
            "dataset_manifest_hash": "base-pretrain-hash",
            "total_tokens_seen": 256,
        },
    )
    return tokenizer, tok_dir, base_ckpt


def test_provenance_blocks_unapproved_synthetic_and_unknown_data(tmp_path: Path) -> None:
    dummy_file = tmp_path / "sft.jsonl"
    dummy_file.write_text("{}\n", encoding="utf-8")

    # Unapproved external model synthetic output MUST be rejected
    bad_synthetic = PostTrainingDatasetProvenance(
        dataset_name="unapproved_distill",
        stage="sft",
        capability_domain="instruction_following",
        origin_type="synthetic_external_model",
        source_origin="third_party_model_dump",
        license="CC-BY-4.0",
        permission_status="approved",
        created_date="2026-12-22",
        data_file=str(dummy_file),
    )
    with pytest.raises(PostTrainingPolicyError, match="explicit_review_approved"):
        validate_post_training_provenance(bad_synthetic)

    # Even with explicit_review_approved, missing synthetic_policy_approval_id MUST fail
    bad_missing_approval = PostTrainingDatasetProvenance(
        dataset_name="synthetic_no_id",
        stage="sft",
        capability_domain="coding",
        origin_type="synthetic_approved",
        source_origin="internal_generator",
        license="MIT",
        permission_status="explicit_review_approved",
        reviewer="Prince Verma",
        created_date="2026-12-22",
        data_file=str(dummy_file),
    )
    with pytest.raises(PostTrainingPolicyError, match="synthetic_policy_approval_id"):
        validate_post_training_provenance(bad_missing_approval)

    # Human-authored licensed data passes cleanly
    valid_human = PostTrainingDatasetProvenance(
        dataset_name="lumo_human_sft_v1",
        stage="sft",
        capability_domain="hindi_hinglish",
        origin_type="human_authored",
        source_origin="local://projectxhub_human_team",
        license="Apache-2.0",
        permission_status="approved",
        created_date="2026-12-22",
        data_file=str(dummy_file),
    )
    assert validate_post_training_provenance(valid_human) == dummy_file.resolve()


def test_sft_packing_masking_and_real_training(tmp_path: Path) -> None:
    tokenizer, tok_dir, base_ckpt = _create_base_checkpoint_and_tokenizer(tmp_path)

    sft_file = tmp_path / "sft_train.jsonl"
    sft_rows = [
        {
            "id": f"ex-{i}",
            "capability": "hindi_hinglish",
            "messages": [
                {"role": "system", "content": "You are LUMO Pro."},
                {"role": "user", "content": "2 + 2 kitna hota hai?"},
                {"role": "assistant", "content": "2 + 2 = 4 hota hai."},
            ],
        }
        for i in range(16)
    ]
    sft_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n", encoding="utf-8"
    )
    val_file = tmp_path / "sft_val.jsonl"
    val_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows[:4]) + "\n", encoding="utf-8"
    )

    train_recs = load_sft_conversations(sft_file)
    val_recs = load_sft_conversations(val_file)

    # Verify packed dataset resets position_ids & isolates document_ids across conversations
    packed_ds = LumoSFTDataset(train_recs, tokenizer, max_seq_len=128, pack_sequences=True)
    assert len(packed_ds) < len(train_recs)  # Multiple conversations packed per window
    sample = packed_ds[0]
    assert set(sample["document_ids"].tolist()) >= {0, 1}
    # At the start of doc 1, position_ids must reset to 0 and label must be -100 (<|bos|>)
    doc1_start = int((sample["document_ids"] == 1).nonzero(as_tuple=True)[0][0].item())
    assert int(sample["position_ids"][doc1_start].item()) == 0
    assert int(sample["labels"][doc1_start].item()) == -100

    # Run real SFT starting from our verified base checkpoint
    prov = PostTrainingDatasetProvenance(
        dataset_name="pytest_sft_human",
        stage="sft",
        capability_domain="hindi_hinglish",
        origin_type="human_authored",
        source_origin="local://pytest",
        license="MIT",
        permission_status="approved",
        created_date="2026-12-22",
        data_file=str(sft_file),
    )
    sft_cfg = SFTConfig(
        run_name="pytest-sft",
        seed=42,
        deterministic=True,
        base_checkpoint_dir=str(base_ckpt),
        tokenizer_dir=str(tok_dir),
        output_dir=str(tmp_path / "sft_out"),
        max_seq_len=128,
        pack_sequences=True,
        batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=2e-3,
        min_learning_rate=2e-4,
        warmup_steps=2,
        max_steps=8,
        eval_interval=4,
        checkpoint_interval=4,
        precision="fp32",
        allow_cpu_training=True,
    )
    trainer = LumoSFTTrainer(
        config=sft_cfg,
        provenance=prov,
        train_records=train_recs,
        val_records=val_recs,
    )
    before = trainer.model.embed_tokens.weight.detach().clone()
    report = trainer.train()

    assert report.status == "COMPLETED"
    assert report.global_step == 8
    assert report.initial_train_loss is not None and report.final_train_loss is not None
    assert report.final_train_loss < report.initial_train_loss
    assert report.best_val_loss is not None
    assert not torch.equal(before, trainer.model.embed_tokens.weight.detach().cpu())

    sft_ckpt = trainer.ckpt_manager.resolve_checkpoint_path("latest")
    ver = verify_checkpoint_directory(sft_ckpt, check_tensor_finiteness=True)
    assert ver.valid is True


def test_dpo_logps_loss_and_real_preference_training(tmp_path: Path) -> None:
    tokenizer, tok_dir, base_ckpt = _create_base_checkpoint_and_tokenizer(tmp_path)

    # 1. Unit-check masked sequence log-probs & DPO loss numerical stability
    logits = torch.randn(2, 6, 16)
    labels = torch.tensor([[-100, -100, 3, 4, 5, 2], [-100, 1, 2, 3, -100, -100]])
    logps = compute_masked_sequence_logps(logits, labels, average_log_prob=False)
    assert logps.shape == (2,)
    assert torch.isfinite(logps).all()
    assert (logps <= 0.0).all()

    loss_val, c_rew, r_rew = compute_dpo_loss(
        policy_chosen_logps=torch.tensor([-5.0, -4.0]),
        policy_rejected_logps=torch.tensor([-8.0, -9.0]),
        ref_chosen_logps=torch.tensor([-6.0, -6.0]),
        ref_rejected_logps=torch.tensor([-6.0, -6.0]),
        beta=0.1,
    )
    assert torch.isfinite(loss_val)
    assert (c_rew > r_rew).all()

    # 2. Build preference dataset (chosen vs rejected)
    pref_file = tmp_path / "dpo_train.jsonl"
    pref_rows = [
        {
            "id": f"pref-{i}",
            "prompt": "2 + 2 kitna hota hai?",
            "chosen": "2 + 2 = 4 hota hai.",
            "rejected": "Shayad 99 hota hai, mujhe nahi pata.",
        }
        for i in range(12)
    ]
    pref_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pref_rows) + "\n", encoding="utf-8"
    )
    train_pairs = load_preference_examples(pref_file)
    val_pairs = train_pairs[:4]

    prov = PostTrainingDatasetProvenance(
        dataset_name="pytest_dpo_human",
        stage="preference",
        capability_domain="instruction_following",
        origin_type="human_authored",
        source_origin="local://pytest",
        license="MIT",
        permission_status="approved",
        created_date="2026-12-22",
        data_file=str(pref_file),
    )
    dpo_cfg = DPOConfig(
        run_name="pytest-dpo",
        seed=42,
        deterministic=True,
        sft_checkpoint_dir=str(base_ckpt),
        tokenizer_dir=str(tok_dir),
        output_dir=str(tmp_path / "dpo_out"),
        beta=0.1,
        max_seq_len=96,
        batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=1,
        max_steps=6,
        eval_interval=3,
        checkpoint_interval=6,
        precision="fp32",
        allow_cpu_training=True,
    )

    trainer = LumoDPOTrainer(
        config=dpo_cfg,
        provenance=prov,
        train_examples=train_pairs,
        val_examples=val_pairs,
    )
    ref_snapshot = trainer.ref_model.embed_tokens.weight.detach().clone()
    policy_before = trainer.policy_model.embed_tokens.weight.detach().clone()

    report = trainer.train()
    assert report.status == "COMPLETED"
    assert report.global_step == 6
    assert report.best_val_loss is not None
    assert report.best_val_preference_accuracy is not None
    # Policy weights updated while frozen reference weights remained untouched
    assert not torch.equal(policy_before, trainer.policy_model.embed_tokens.weight.detach().cpu())
    assert torch.equal(ref_snapshot, trainer.ref_model.embed_tokens.weight.detach().cpu())

    dpo_ckpt = trainer.ckpt_manager.resolve_checkpoint_path("latest")
    assert verify_checkpoint_directory(dpo_ckpt, check_tensor_finiteness=True).valid is True
