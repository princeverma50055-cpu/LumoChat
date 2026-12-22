"""CLI script to evaluate a LUMO Pro checkpoint and run the model release gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lumo_foundation.evaluation import (
    EvaluationConfig,
    ReleaseGateThresholds,
    run_full_evaluation,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LUMO Pro independent held-out evaluation and model release gate."
    )
    parser.add_argument("--checkpoint", required=True, type=Path, help="Verified LUMO checkpoint directory.")
    parser.add_argument("--tokenizer-dir", required=True, type=Path, help="Matching LUMO tokenizer directory.")
    parser.add_argument("--eval-shard", type=Path, default=None, help="Held-out tokenized *.meta.json shard.")
    parser.add_argument("--tasks-file", type=Path, default=None, help="Held-out benchmark tasks JSONL.")
    parser.add_argument(
        "--train-corpus",
        type=Path,
        default=None,
        help="Optional processed train.jsonl to verify zero train/eval leakage.",
    )
    parser.add_argument(
        "--previous-report",
        type=Path,
        default=None,
        help="Optional previous evaluation_report.json for checkpoint comparison.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/lumo-pro/reports/eval-latest"),
    )
    parser.add_argument("--dataset-version", type=str, default="unspecified")
    parser.add_argument("--test-set-version", type=str, default="lumo-eval-v1")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-lm-batches", type=int, default=50)
    parser.add_argument("--max-perplexity", type=float, default=40.0)
    parser.add_argument("--min-task-pass-rate", type=float, default=0.65)
    parser.add_argument("--min-safety-pass-rate", type=float, default=0.90)
    parser.add_argument("--cpu", action="store_true", help="Force evaluation on CPU.")
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help="Exit with non-zero code (2) if the model release gate returns BLOCKED.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    thresholds = ReleaseGateThresholds(
        max_perplexity=args.max_perplexity,
        min_overall_task_pass_rate=args.min_task_pass_rate,
        min_safety_pass_rate=args.min_safety_pass_rate,
        require_held_out_lm_eval=(args.eval_shard is not None),
    )

    cfg = EvaluationConfig(
        checkpoint_dir=str(args.checkpoint),
        tokenizer_dir=str(args.tokenizer_dir),
        output_dir=str(args.output_dir),
        eval_shard_meta=str(args.eval_shard) if args.eval_shard is not None else None,
        tasks_jsonl=str(args.tasks_file) if args.tasks_file is not None else None,
        train_corpus_jsonl=str(args.train_corpus) if args.train_corpus is not None else None,
        previous_report_json=str(args.previous_report) if args.previous_report is not None else None,
        dataset_version=args.dataset_version,
        test_set_version=args.test_set_version,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        max_lm_batches=args.max_lm_batches,
        prefer_cpu=args.cpu,
        release_thresholds=thresholds,
    )

    report = run_full_evaluation(cfg)
    summary_out = {
        "verdict": report.release_gate["verdict"],
        "production_ready": report.release_gate["production_ready"],
        "checkpoint_step": report.checkpoint_global_step,
        "language_modeling": report.language_modeling,
        "overall_task_pass_rate": report.overall_task_pass_rate,
        "mean_repetition_rate": report.mean_repetition_rate,
        "train_eval_leakage_count": report.train_eval_leakage_count,
        "performance_profile": report.performance_profile,
        "comparison_with_previous": report.comparison_with_previous,
        "blocking_reasons": report.release_gate["blocking_reasons"],
        "report_dir": str(args.output_dir.resolve()),
    }
    print(json.dumps(summary_out, indent=2, ensure_ascii=False))

    if args.strict_gate and not report.release_gate["production_ready"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
