"""CLI hardware preflight check before training LUMO Pro."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lumo_foundation.hardware import evaluate_training_preflight
from lumo_foundation.model import LumoProConfig, get_preset_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run hardware & precision preflight verification for LUMO Pro training."
    )
    parser.add_argument(
        "--preset",
        choices=["tiny-cpu", "50m", "100m", "500m"],
        default="50m",
        help="Target model preset to evaluate against available hardware.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=None,
        help="Optional explicit model config JSON/YAML overriding --preset.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument(
        "--precision",
        choices=["auto", "fp32", "bf16", "fp16"],
        default="auto",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--allow-cpu-training", action="store_true")
    parser.add_argument("--storage-path", type=Path, default=Path("."))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_cfg = (
        LumoProConfig.load(args.model_config)
        if args.model_config is not None
        else get_preset_config(args.preset)
    )
    report = evaluate_training_preflight(
        model_config=model_cfg,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        precision=args.precision,
        gradient_checkpointing=args.gradient_checkpointing,
        storage_path=args.storage_path,
        allow_cpu_training=args.allow_cpu_training,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
