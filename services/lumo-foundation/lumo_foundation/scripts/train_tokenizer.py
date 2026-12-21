"""CLI script to train LUMO Pro's independent Byte-Level BPE tokenizer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lumo_foundation.tokenizer import (
    TokenizerTrainingConfig,
    train_lumo_tokenizer,
    verify_tokenizer_artifacts,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train LUMO Pro's independent Byte-Level BPE tokenizer from approved local corpora."
    )
    parser.add_argument(
        "--corpus",
        nargs="+",
        required=True,
        type=Path,
        help="One or more approved corpus files (.jsonl, .json, .txt, .md, .py).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/lumo-pro/tokenizer/v1"),
        help="Directory where tokenizer artifacts and SHA-256 manifests will be saved.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32768,
        help="Target vocabulary size (must match LumoProConfig.vocab_size).",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum subword pair frequency for BPE merges.",
    )
    parser.add_argument(
        "--tokenizer-version",
        type=str,
        default="lumo-bpe-v1",
        help="Version identifier recorded in tokenizer manifests.",
    )
    parser.add_argument(
        "--text-field",
        type=str,
        default="text",
        help="JSON/JSONL field name containing document text.",
    )
    parser.add_argument(
        "--normalization",
        choices=["NFC", "NFKC", "NONE"],
        default="NFC",
        help="Unicode normalization mode (default: NFC for Indic/Devanagari + code safety).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = TokenizerTrainingConfig(
        tokenizer_version=args.tokenizer_version,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        text_field=args.text_field,
        normalization=args.normalization,
    )

    result = train_lumo_tokenizer(
        corpus_paths=args.corpus,
        output_dir=args.output_dir,
        config=config,
    )
    verification = verify_tokenizer_artifacts(result.output_dir)

    print(
        json.dumps(
            {
                "status": "TRAINED_AND_VERIFIED",
                "training": result.to_dict(),
                "verification": verification,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
