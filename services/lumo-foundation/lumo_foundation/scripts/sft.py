"""CLI script to execute Stage A Supervised Fine-Tuning (SFT) on LUMO Pro."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lumo_foundation.post_training import (
    LumoSFTTrainer,
    SFTConfig,
    load_post_training_provenance,
    load_sft_conversations,
    validate_post_training_provenance,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage A Supervised Fine-Tuning (SFT) on a verified LUMO Pro base checkpoint."
    )
    parser.add_argument("--provenance", required=True, type=Path, help="Approved SFT provenance manifest (.json/.yaml).")
    parser.add_argument("--val-data", type=Path, default=None, help="Optional held-out SFT validation JSONL.")
    parser.add_argument("--config", type=Path, default=None, help="Optional SFTConfig JSON/YAML.")
    parser.add_argument("--base-checkpoint", type=Path, default=None)
    parser.add_argument("--tokenizer-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-packing", action="store_true")
    parser.add_argument("--allow-cpu-training", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = SFTConfig.load(args.config) if args.config is not None else SFTConfig()

    if args.base_checkpoint is not None:
        cfg.base_checkpoint_dir = str(args.base_checkpoint)
    if args.tokenizer_dir is not None:
        cfg.tokenizer_dir = str(args.tokenizer_dir)
    if args.output_dir is not None:
        cfg.output_dir = str(args.output_dir)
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
    if args.no_packing:
        cfg.pack_sequences = False
    if args.allow_cpu_training:
        cfg.allow_cpu_training = True
    cfg.validate()

    provenance, base_dir = load_post_training_provenance(args.provenance)
    train_file = validate_post_training_provenance(provenance, base_dir=base_dir, require_file_exists=True)
    train_records = load_sft_conversations(train_file)
    val_records = load_sft_conversations(args.val_data) if args.val_data is not None else None

    trainer = LumoSFTTrainer(
        config=cfg,
        provenance=provenance,
        train_records=train_records,
        val_records=val_records,
        provenance_base_dir=base_dir,
    )
    report = trainer.train()
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
