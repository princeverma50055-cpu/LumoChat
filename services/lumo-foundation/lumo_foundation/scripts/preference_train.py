"""CLI script to execute Stage B Direct Preference Optimization (DPO) on LUMO Pro."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lumo_foundation.post_training import (
    DPOConfig,
    LumoDPOTrainer,
    load_post_training_provenance,
    load_preference_examples,
    validate_post_training_provenance,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage B Direct Preference Optimization (DPO) on a verified LUMO Pro SFT checkpoint."
    )
    parser.add_argument("--provenance", required=True, type=Path, help="Approved preference provenance manifest.")
    parser.add_argument("--val-data", type=Path, default=None, help="Optional held-out preference validation JSONL.")
    parser.add_argument("--config", type=Path, default=None, help="Optional DPOConfig JSON/YAML.")
    parser.add_argument("--sft-checkpoint", type=Path, default=None)
    parser.add_argument("--tokenizer-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--allow-cpu-training", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = DPOConfig.load(args.config) if args.config is not None else DPOConfig()

    if args.sft_checkpoint is not None:
        cfg.sft_checkpoint_dir = str(args.sft_checkpoint)
    if args.tokenizer_dir is not None:
        cfg.tokenizer_dir = str(args.tokenizer_dir)
    if args.output_dir is not None:
        cfg.output_dir = str(args.output_dir)
    if args.beta is not None:
        cfg.beta = args.beta
    if args.max_seq_len is not None:
        cfg.max_seq_len = args.max_seq_len
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.grad_accum is not None:
        cfg.gradient_accumulation_steps = args.grad_accum
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.allow_cpu_training:
        cfg.allow_cpu_training = True
    cfg.validate()

    provenance, base_dir = load_post_training_provenance(args.provenance)
    train_file = validate_post_training_provenance(provenance, base_dir=base_dir, require_file_exists=True)
    train_examples = load_preference_examples(train_file)
    val_examples = load_preference_examples(args.val_data) if args.val_data is not None else None

    trainer = LumoDPOTrainer(
        config=cfg,
        provenance=provenance,
        train_examples=train_examples,
        val_examples=val_examples,
        provenance_base_dir=base_dir,
    )
    report = trainer.train()
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
