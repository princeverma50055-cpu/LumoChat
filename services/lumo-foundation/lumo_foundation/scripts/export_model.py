"""CLI script to export a lightweight, verified inference-only LUMO Pro model bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lumo_foundation.checkpointing import (
    LumoCheckpointManager,
    verify_checkpoint_directory,
)
from lumo_foundation.tokenizer import verify_tokenizer_artifacts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a verified inference-only LUMO Pro bundle (safetensors + config + tokenizer)."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=str,
        help="Checkpoint directory path, or 'best'/'latest' when --checkpoint-root is set.",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=None,
        help="Optional checkpoints root directory used to resolve 'best' or 'latest'.",
    )
    parser.add_argument(
        "--tokenizer-dir",
        required=True,
        type=Path,
        help="Verified LUMO tokenizer directory to bundle inside the export.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/lumo-pro/exports/lumo-pro-v1"),
        help="Destination directory for the exported inference bundle.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tok_verification = verify_tokenizer_artifacts(args.tokenizer_dir)

    if args.checkpoint_root is not None:
        mgr = LumoCheckpointManager(args.checkpoint_root)
        src_target: str | Path = args.checkpoint
    else:
        ckpt_path = Path(args.checkpoint).resolve()
        mgr = LumoCheckpointManager(ckpt_path.parent)
        src_target = ckpt_path

    export_dir = mgr.export_inference_checkpoint(
        source_target=src_target,
        export_dir=args.output_dir,
        tokenizer_dir=args.tokenizer_dir,
    )
    export_ver = verify_checkpoint_directory(
        export_dir,
        check_tensor_finiteness=True,
        require_training_state=False,
    )

    print(
        json.dumps(
            {
                "status": "EXPORTED_AND_VERIFIED",
                "export_dir": str(export_dir),
                "checkpoint_verification": export_ver.to_dict(),
                "tokenizer_verification": tok_verification,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
