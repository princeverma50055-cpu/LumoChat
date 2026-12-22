"""CLI script to prepare cleaned, deduplicated, and tokenized LUMO Pro datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lumo_foundation.data import (
    DatasetMixtureConfig,
    PreparationConfig,
    load_source_specs,
    prepare_tokenized_corpus,
)
from lumo_foundation.tokenizer import LumoTokenizer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare cleaned, PII-redacted, deduplicated, and tokenized LUMO Pro shards."
    )
    parser.add_argument("--manifest", required=True, type=Path, help="Approved sources manifest (.json/.yaml).")
    parser.add_argument("--tokenizer-dir", required=True, type=Path, help="Trained LUMO tokenizer directory.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--tokenized-dir", type=Path, default=Path("data/tokenized"))
    parser.add_argument(
        "--eval-files",
        nargs="*",
        type=Path,
        default=[],
        help="Optional held-out evaluation files used to block train/test contamination.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.90)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--disable-near-dedup", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    specs, base_dir = load_source_specs(args.manifest)
    tokenizer = LumoTokenizer.load(args.tokenizer_dir, verify_checksums=True)

    cfg = PreparationConfig(
        mixture=DatasetMixtureConfig(
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        ),
        enable_near_dedup=not args.disable_near_dedup,
    )

    summary = prepare_tokenized_corpus(
        source_specs=specs,
        tokenizer=tokenizer,
        processed_dir=args.processed_dir,
        tokenized_dir=args.tokenized_dir,
        base_dir=base_dir,
        config=cfg,
        held_out_eval_paths=args.eval_files,
    )

    print(json.dumps({"status": "PREPARED", **summary.to_dict()}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
