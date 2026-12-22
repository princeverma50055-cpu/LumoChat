"""Determinism and reproducibility verification tests for LUMO Pro."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from lumo_foundation.checkpointing import capture_rng_state, restore_rng_state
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
from lumo_foundation.training import LumoPretrainer, TrainingConfig, seed_everything


def test_rng_state_json_round_trip() -> None:
    seed_everything(2026, deterministic=True)
    _ = random.random()
    _ = np.random.rand(3)
    _ = torch.randn(3)

    snapshot = capture_rng_state()
    expected_py = random.random()
    expected_np = np.random.rand(4)
    expected_torch = torch.randn(4)

    # Advance RNGs further, then restore snapshot
    _ = random.random()
    _ = np.random.rand(10)
    _ = torch.randn(10)

    restore_rng_state(snapshot)
    assert random.random() == expected_py
    assert np.array_equal(np.random.rand(4), expected_np)
    assert torch.equal(torch.randn(4), expected_torch)


def test_identical_seeded_cpu_pretraining_runs_match(tmp_path: Path) -> None:
    raw = tmp_path / "repro.jsonl"
    rows = [
        {"text": f"Repro record {i}: deterministic seeds guarantee reproducible CPU pretraining."}
        for i in range(28)
    ]
    raw.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    tok_dir = tmp_path / "tokenizer"
    train_lumo_tokenizer(
        corpus_paths=[raw],
        output_dir=tok_dir,
        config=TokenizerTrainingConfig(
            tokenizer_version="lumo-bpe-repro",
            vocab_size=320,
            min_frequency=2,
        ),
    )
    tokenizer = LumoTokenizer.load(tok_dir, verify_checksums=True)

    spec = DatasetSourceSpec(
        source_name="repro_src",
        origin="local://repro",
        license="MIT",
        permission_status="approved",
        language="english",
        category="educational",
        collection_date="2026-12-22",
        file_path=str(raw),
    )
    summary = prepare_tokenized_corpus(
        source_specs=[spec],
        tokenizer=tokenizer,
        processed_dir=tmp_path / "processed",
        tokenized_dir=tmp_path / "tokenized",
        config=PreparationConfig(
            mixture=DatasetMixtureConfig(seed=77, train_ratio=0.80, val_ratio=0.10, test_ratio=0.10),
            cleaning=CleaningConfig(min_chars=20),
            enable_near_dedup=False,
        ),
    )

    def _run_once(run_subdir: str) -> tuple[float, torch.Tensor]:
        seed_everything(77, deterministic=True)
        train_loader, val_loader = create_pretraining_dataloaders(
            tokenized_dir=summary.tokenized_dir,
            seq_len=24,
            batch_size=2,
            seed=77,
        )
        m_cfg = get_preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size)
        model = LumoProForCausalLM(m_cfg)
        t_cfg = TrainingConfig(
            run_name=run_subdir,
            seed=77,
            deterministic=True,
            model_preset="tiny-cpu",
            tokenizer_dir=str(tok_dir),
            tokenized_dir=str(summary.tokenized_dir),
            output_dir=str(tmp_path / run_subdir),
            seq_len=24,
            batch_size=2,
            gradient_accumulation_steps=1,
            learning_rate=1e-3,
            min_learning_rate=1e-4,
            warmup_steps=1,
            max_steps=4,
            eval_interval=4,
            checkpoint_interval=4,
            precision="fp32",
            allow_cpu_training=True,
        )
        trainer = LumoPretrainer(
            model=model,
            tokenizer=tokenizer,
            train_loader=train_loader,
            val_loader=val_loader,
            config=t_cfg,
        )
        rep = trainer.train()
        assert rep.final_train_loss is not None
        return rep.final_train_loss, model.embed_tokens.weight.detach().cpu().clone()

    loss_1, weights_1 = _run_once("run_a")
    loss_2, weights_2 = _run_once("run_b")
    assert loss_1 == loss_2
    assert torch.allclose(weights_1, weights_2, atol=1e-6)
