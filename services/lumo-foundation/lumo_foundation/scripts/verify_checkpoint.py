"""CLI script to verify SHA-256 integrity and tensor validity of a LUMO Pro checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lumo_foundation.checkpointing import (
    CheckpointIntegrityError,
    LumoCheckpointManager,
    verify_checkpoint_directory,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify SHA-256 checksums, config match, and tensor finiteness of a LUMO checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=str,
        help="Path to a checkpoint directory, or 'latest'/'best' when --checkpoint-root is set.",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=None,
        help="Optional checkpoints root directory used to resolve 'latest' or 'best'.",
    )
    parser.add_argument(
        "--require-training-state",
        action="store_true",
        help="Fail if training_state.pt (optimizer/scheduler) is absent.",
    )
    parser.add_argument(
        "--skip-finiteness",
        action="store_true",
        help="Skip scanning all weight elements for NaN/Inf (faster on huge checkpoints).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.checkpoint_root is not None:
            mgr = LumoCheckpointManager(args.checkpoint_root)
            target_dir = mgr.resolve_checkpoint_path(args.checkpoint)
        else:
            target_dir = Path(args.checkpoint).resolve()

        result = verify_checkpoint_directory(
            checkpoint_dir=target_dir,
            check_tensor_finiteness=not args.skip_finiteness,
            require_training_state=args.require_training_state,
        )
        print(json.dumps({"status": "VERIFIED", **result.to_dict()}, indent=2))
        return 0
    except CheckpointIntegrityError as exc:
        print(json.dumps({"status": "CORRUPTED_OR_INVALID", "error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
