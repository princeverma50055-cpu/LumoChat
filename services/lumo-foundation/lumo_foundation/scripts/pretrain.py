"""CLI script to execute real LUMO Pro foundation pretraining."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from lumo_foundation.data import LumoMemmapTokenDataset
from lumo_foundation.model import LumoProConfig, LumoProForCausalLM, get_preset_config
from lumo_foundation.tokenizer import LumoTokenizer
from lumo_foundation.training import (
    LumoPretrainer,
    TrainingConfig,
    dataloader_worker_init_fn,
    seed_everything,
)


def _try_build_checkpoint_manager(checkpoint_dir: Path) -> Any | None:
    """Auto-connect Phase 5 LumoCheckpointManager once installed (zero edits needed)."""
    try:
        mod = importlib.import_module("lumo_foundation.checkpointing.manager")
        cls = getattr(mod, "LumoCheckpointManager", None)
        if cls is not None:
            return cls(checkpoint_dir=checkpoint_dir)
    except ModuleNotFoundError:
        return None
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run genuine PyTorch pretraining for LUMO Pro.")
    parser.add_argument("--config", type=Path, default=None, help="Optional TrainingConfig JSON/YAML.")
    parser.add_argument("--preset", choices=["tiny-cpu", "50m", "100m", "500m"], default=None)
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--tokenizer-dir", type=Path, default=None)
    parser.add_argument("--tokenized-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default=None)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--allow-cpu-training", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume target: 'latest', 'best', or explicit checkpoint directory path.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = TrainingConfig.load(args.config) if args.config is not None else TrainingConfig()

    if args.preset is not None:
        cfg.model_preset = args.preset
    if args.model_config is not None:
        cfg.model_config_path = str(args.model_config)
    if args.tokenizer_dir is not None:
        cfg.tokenizer_dir = str(args.tokenizer_dir)
    if args.tokenized_dir is not None:
        cfg.tokenized_dir = str(args.tokenized_dir)
    if args.output_dir is not None:
        cfg.output_dir = str(args.output_dir)
    if args.seq_len is not None:
        cfg.seq_len = args.seq_len
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.grad_accum is not None:
        cfg.gradient_accumulation_steps = args.grad_accum
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.warmup_steps is not None:
        cfg.warmup_steps = args.warmup_steps
    if args.eval_interval is not None:
        cfg.eval_interval = args.eval_interval
    if args.checkpoint_interval is not None:
        cfg.checkpoint_interval = args.checkpoint_interval
    if args.precision is not None:
        cfg.precision = args.precision
    if args.gradient_checkpointing:
        cfg.gradient_checkpointing = True
    if args.allow_cpu_training:
        cfg.allow_cpu_training = True
    if args.seed is not None:
        cfg.seed = args.seed
    cfg.validate()

    seed_everything(cfg.seed, deterministic=cfg.deterministic)

    # 1. Load verified tokenizer
    tokenizer = LumoTokenizer.load(cfg.tokenizer_dir, verify_checksums=True)

    # 2. Validate dataset split manifest & tokenizer alignment
    tok_dir = Path(cfg.tokenized_dir).resolve()
    split_manifest_path = tok_dir / "split_manifest.json"
    dataset_manifest_hash = "unrecorded"
    if split_manifest_path.is_file():
        sm = json.loads(split_manifest_path.read_text(encoding="utf-8"))
        dataset_manifest_hash = str(sm.get("manifest_sha256", "unrecorded"))
        if sm.get("tokenizer_sha256") and sm["tokenizer_sha256"] != tokenizer.master_sha256:
            raise ValueError(
                "Tokenizer SHA-256 mismatch between loaded tokenizer and tokenized dataset manifest. "
                "Re-tokenize the dataset or load the matching tokenizer version."
            )

    # 3. Build model from scratch
    if cfg.model_config_path:
        model_cfg = LumoProConfig.load(cfg.model_config_path)
    else:
        model_cfg = get_preset_config(cfg.model_preset, vocab_size=tokenizer.vocab_size)  # type: ignore[arg-type]
    tokenizer.validate_model_compatibility(model_cfg)
    model = LumoProForCausalLM(model_cfg)

    # 4. Build deterministic DataLoaders
    train_ds = LumoMemmapTokenDataset(tok_dir / "train.meta.json", seq_len=cfg.seq_len)
    if len(train_ds) == 0:
        raise ValueError(f"Training dataset at {tok_dir / 'train.meta.json'} has 0 sequences.")

    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        generator=gen,
        worker_init_fn=dataloader_worker_init_fn if cfg.num_workers > 0 else None,
    )

    val_meta = tok_dir / "validation.meta.json"
    val_loader = None
    if val_meta.is_file():
        val_ds = LumoMemmapTokenDataset(val_meta, seq_len=cfg.seq_len)
        if len(val_ds) > 0:
            val_loader = DataLoader(
                val_ds,
                batch_size=cfg.batch_size,
                shuffle=False,
                num_workers=cfg.num_workers,
                pin_memory=cfg.pin_memory,
            )

    # 5. Attach Phase 5 CheckpointManager automatically if present
    ckpt_dir = Path(cfg.output_dir).resolve() / "checkpoints"
    ckpt_manager = _try_build_checkpoint_manager(ckpt_dir)
    if args.resume is not None and ckpt_manager is None:
        raise RuntimeError(
            "Cannot execute --resume before Phase 5 (lumo_foundation.checkpointing.manager) is installed."
        )

    trainer = LumoPretrainer(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg,
        dataset_manifest_hash=dataset_manifest_hash,
        checkpoint_manager=ckpt_manager,
    )
    report = trainer.train(resume_from=args.resume)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
