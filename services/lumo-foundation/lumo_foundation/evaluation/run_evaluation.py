"""End-to-end LUMO Pro independent evaluation orchestrator and report generator."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from lumo_foundation.checkpointing import (
    LumoCheckpointManager,
    verify_checkpoint_directory,
)
from lumo_foundation.data import ContaminationGuard, LumoMemmapTokenDataset
from lumo_foundation.evaluation.benchmarks import (
    CATEGORY_METHODOLOGY_AND_LIMITATIONS,
    CategoryScoreSummary,
    EvalTask,
    TaskEvalResult,
    default_smoke_eval_tasks,
    evaluate_benchmark_tasks,
    load_eval_tasks,
)
from lumo_foundation.evaluation.metrics import (
    LanguageModelingMetrics,
    PerformanceProfile,
    evaluate_language_modeling,
)
from lumo_foundation.evaluation.release_gate import (
    ReleaseGateDecision,
    ReleaseGateThresholds,
    compare_with_previous_report,
    evaluate_release_gate,
)
from lumo_foundation.hardware import detect_hardware
from lumo_foundation.model import LumoProConfig, LumoProForCausalLM
from lumo_foundation.tokenizer import LumoTokenizer

KNOWN_EVALUATION_LIMITATIONS: tuple[str, ...] = (
    "Perplexity alone does not guarantee helpfulness, factual accuracy, or safety.",
    "Static AST coding checks verify syntax and required symbols without running arbitrary untrusted code.",
    "Heuristic abstention and safety checks are baseline screens and do not replace human red-teaming.",
    "No comparative claims against third-party frontier models (GPT, Gemini, Claude) are made or implied.",
)


@dataclass
class EvaluationConfig:
    """Configuration for a reproducible LUMO Pro evaluation run."""

    checkpoint_dir: str
    tokenizer_dir: str
    output_dir: str = "artifacts/lumo-pro/reports/eval-latest"
    eval_shard_meta: str | None = None
    tasks_jsonl: str | None = None
    train_corpus_jsonl: str | None = None
    previous_report_json: str | None = None
    dataset_version: str = "unspecified"
    test_set_version: str = "lumo-eval-v1"
    seq_len: int = 256
    batch_size: int = 4
    max_lm_batches: int | None = 50
    prefer_cpu: bool = False
    release_thresholds: ReleaseGateThresholds = field(default_factory=ReleaseGateThresholds)


@dataclass
class EvaluationReport:
    """Complete, verifiable LUMO Pro evaluation report."""

    report_version: str
    evaluated_at_utc: str
    model_id: str
    architecture_version: str
    checkpoint_dir: str
    checkpoint_sha256: str
    checkpoint_global_step: int
    parameter_count: int
    tokenizer_version: str
    tokenizer_sha256: str
    dataset_version: str
    test_set_version: str
    test_set_sha256: str
    used_builtin_smoke_tasks: bool
    train_eval_leakage_count: int
    hardware_summary: dict[str, Any]
    language_modeling: dict[str, Any] | None
    overall_task_pass_rate: float
    mean_repetition_rate: float
    total_tasks_evaluated: int
    category_summaries: list[dict[str, Any]]
    failed_cases: list[dict[str, Any]]
    performance_profile: dict[str, Any]
    comparison_with_previous: dict[str, Any] | None
    release_gate: dict[str, Any]
    methodology_and_limitations: dict[str, Any]
    known_limitations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, output_dir: str | Path) -> tuple[Path, Path]:
        out = Path(output_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / "evaluation_report.json"
        md_path = out / "evaluation_summary.md"

        json_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        md_path.write_text(self.render_markdown(), encoding="utf-8")
        return json_path, md_path

    def render_markdown(self) -> str:
        gate = self.release_gate
        lm = self.language_modeling
        lines = [
            f"# LUMO Pro Evaluation Report (`{self.model_id}`)",
            "",
            f"- **Verdict:** `{gate['verdict']}` ({gate['passed_checks']}/{gate['total_checks']} gates passed)",
            f"- **Evaluated At (UTC):** {self.evaluated_at_utc}",
            f"- **Checkpoint Step:** {self.checkpoint_global_step} (`{self.checkpoint_sha256[:16]}...`)",
            f"- **Parameters:** {self.parameter_count:,}",
            f"- **Tokenizer:** `{self.tokenizer_version}` (`{self.tokenizer_sha256[:16]}...`)",
            f"- **Dataset / Test Set Version:** `{self.dataset_version}` / `{self.test_set_version}`",
            f"- **Train/Eval Leakage Count:** {self.train_eval_leakage_count}",
            "",
            "## Held-Out Language Modeling Metrics",
        ]
        if lm is not None:
            lines.extend(
                [
                    f"- **Eval Loss:** {lm['eval_loss']}",
                    f"- **Perplexity:** {lm['perplexity']}",
                    f"- **Top-1 Token Accuracy:** {lm['top1_token_accuracy']}",
                    f"- **Top-5 Token Accuracy:** {lm['top5_token_accuracy']}",
                    f"- **Tokens Evaluated:** {lm['tokens_evaluated']:,}",
                ]
            )
        else:
            lines.append("- Not executed (no `--eval-shard` provided).")

        lines.extend(
            [
                "",
                "## Task-Based Benchmark Results",
                f"- **Overall Task Pass Rate:** {self.overall_task_pass_rate} ({self.total_tasks_evaluated} tasks)",
                f"- **Mean Trigram Repetition Rate:** {self.mean_repetition_rate}",
                "",
                "| Category | Passed / Total | Pass Rate | Mean Score | Repetition |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for c in self.category_summaries:
            lines.append(
                f"| `{c['category']}` | {c['passed_tasks']}/{c['total_tasks']} | "
                f"{c['pass_rate']} | {c['mean_score']} | {c['mean_repetition_rate']} |"
            )

        perf = self.performance_profile
        lines.extend(
            [
                "",
                "## Latency, Throughput & Memory",
                f"- **Device:** `{perf['device']}`",
                f"- **Mean TTFT:** {perf['mean_ttft_ms']} ms",
                f"- **Mean Latency/Token:** {perf['mean_ms_per_token']} ms",
                f"- **Throughput:** {perf['throughput_tokens_per_sec']} tokens/sec",
                f"- **Peak RSS / CUDA Memory:** {perf['peak_process_rss_mb']} MB / {perf['peak_cuda_memory_mb']} MB",
                "",
                "## Release Gate Decisions",
            ]
        )
        if gate["blocking_reasons"]:
            lines.append("**Blocking Reasons:**")
            for reason in gate["blocking_reasons"]:
                lines.append(f"- {reason}")
        else:
            lines.append("All configured release gates passed.")

        lines.extend(["", "## Known Limitations"])
        for lim in self.known_limitations:
            lines.append(f"- {lim}")
        lines.append("")
        return "\n".join(lines)


def _hash_tasks(tasks: list[EvalTask]) -> str:
    canonical = json.dumps([asdict(t) for t in tasks], sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _detect_train_eval_leakage(
    tasks: list[EvalTask],
    train_corpus_jsonl: str | Path | None,
) -> int:
    """Count how many evaluation prompts overlap with the training corpus via ContaminationGuard."""
    if train_corpus_jsonl is None:
        return 0
    train_path = Path(train_corpus_jsonl).resolve()
    if not train_path.is_file():
        raise FileNotFoundError(f"Training corpus JSONL for leakage check not found: {train_path}")

    guard = ContaminationGuard(ngram_size=8)
    for t in tasks:
        guard.register_eval_document(t.prompt)

    leaked = 0
    with train_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = obj.get("text") if isinstance(obj, dict) else None
            if isinstance(text, str) and guard.is_contaminated(text):
                leaked += 1
    return leaked


def run_full_evaluation(config: EvaluationConfig) -> EvaluationReport:
    """Execute the full independent LUMO Pro evaluation suite and release gate."""
    ckpt_dir = Path(config.checkpoint_dir).resolve()
    tok_dir = Path(config.tokenizer_dir).resolve()

    # 1. Verify checkpoint and tokenizer integrity strictly
    ckpt_ver = verify_checkpoint_directory(
        ckpt_dir, check_tensor_finiteness=True, require_training_state=False
    )
    tokenizer = LumoTokenizer.load(tok_dir, verify_checksums=True)
    if ckpt_ver.tokenizer_sha256 and ckpt_ver.tokenizer_sha256 != tokenizer.master_sha256:
        raise ValueError(
            "Tokenizer SHA-256 mismatch between checkpoint and evaluation tokenizer directory."
        )

    model_cfg = LumoProConfig.load(ckpt_dir / "model_config.json")
    tokenizer.validate_model_compatibility(model_cfg)

    # 2. Select honest device
    hw = detect_hardware(storage_path=config.output_dir)
    device = torch.device("cuda:0" if (hw.cuda_available and not config.prefer_cpu) else "cpu")

    # 3. Load our own local LUMO Pro checkpoint
    model = LumoProForCausalLM(model_cfg)
    loader = LumoCheckpointManager(ckpt_dir.parent)
    loader.load_checkpoint(
        target=ckpt_dir,
        model=model,
        map_location=device,
        restore_rng=False,
        verify_integrity=False,
    )
    model.eval()

    # 4. Held-out language modeling evaluation (perplexity + Top-1/Top-5)
    lm_metrics: LanguageModelingMetrics | None = None
    if config.eval_shard_meta is not None:
        eval_seq_len = min(config.seq_len, model_cfg.max_position_embeddings)
        ds = LumoMemmapTokenDataset(meta_path=config.eval_shard_meta, seq_len=eval_seq_len)
        if len(ds) > 0:
            dl: DataLoader[dict[str, torch.Tensor]] = DataLoader(
                ds, batch_size=config.batch_size, shuffle=False
            )
            lm_metrics = evaluate_language_modeling(
                model=model,
                dataloader=dl,
                device=device,
                max_batches=config.max_lm_batches,
            )

    # 5. Load held-out task benchmark suite & verify zero train/eval leakage
    used_smoke = config.tasks_jsonl is None
    tasks = load_eval_tasks(config.tasks_jsonl) if config.tasks_jsonl else default_smoke_eval_tasks()
    test_set_sha256 = _hash_tasks(tasks)
    leakage_count = _detect_train_eval_leakage(tasks, config.train_corpus_jsonl)

    # 6. Execute task-based benchmarks & measure latency/throughput/memory
    task_results: list[TaskEvalResult]
    cat_summaries: list[CategoryScoreSummary]
    perf: PerformanceProfile
    task_results, cat_summaries, perf = evaluate_benchmark_tasks(
        model=model,
        tokenizer=tokenizer,
        tasks=tasks,
        device=device,
    )

    total_tasks = len(task_results)
    passed_tasks = sum(1 for r in task_results if r.passed)
    overall_pass_rate = round(passed_tasks / max(1, total_tasks), 4)
    mean_rep = round(
        sum(r.trigram_repetition_rate for r in task_results) / max(1, total_tasks), 4
    )
    failed_cases = [r.to_dict() for r in task_results if not r.passed]

    # 7. Compare against previous LUMO Pro checkpoint if provided
    comparison: dict[str, Any] | None = None
    if config.previous_report_json is not None:
        prev_path = Path(config.previous_report_json).resolve()
        if not prev_path.is_file():
            raise FileNotFoundError(f"Previous evaluation report not found: {prev_path}")
        prev_doc = json.loads(prev_path.read_text(encoding="utf-8"))
        comparison = compare_with_previous_report(
            current_lm=lm_metrics,
            current_overall_pass_rate=overall_pass_rate,
            current_categories=cat_summaries,
            previous_report=prev_doc,
        )

    # 8. Execute quantitative Model Release Gate
    gate_decision: ReleaseGateDecision = evaluate_release_gate(
        checkpoint_verified=ckpt_ver.valid,
        leakage_count=leakage_count,
        lm_metrics=lm_metrics,
        category_summaries=cat_summaries,
        overall_task_pass_rate=overall_pass_rate,
        mean_repetition_rate=mean_rep,
        total_tasks=total_tasks,
        thresholds=config.release_thresholds,
    )

    limitations = list(KNOWN_EVALUATION_LIMITATIONS)
    if used_smoke:
        limitations.insert(
            0,
            "Built-in 10-task smoke suite was used; real release qualification requires a larger held-out test set.",
        )

    report = EvaluationReport(
        report_version="lumo-eval-report-v1",
        evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
        model_id=model_cfg.model_id,
        architecture_version=model_cfg.architecture_version,
        checkpoint_dir=str(ckpt_dir),
        checkpoint_sha256=ckpt_ver.master_sha256,
        checkpoint_global_step=ckpt_ver.global_step,
        parameter_count=model_cfg.estimate_parameter_count(),
        tokenizer_version=tokenizer.tokenizer_version,
        tokenizer_sha256=tokenizer.master_sha256,
        dataset_version=config.dataset_version,
        test_set_version=config.test_set_version if not used_smoke else "builtin-smoke-v1",
        test_set_sha256=test_set_sha256,
        used_builtin_smoke_tasks=used_smoke,
        train_eval_leakage_count=leakage_count,
        hardware_summary={
            "os": hw.os_name,
            "cpu_cores": hw.cpu_cores_logical,
            "cuda_available": hw.cuda_available,
            "gpu_names": [g.name for g in hw.gpus],
            "pytorch_version": hw.pytorch_version,
        },
        language_modeling=lm_metrics.to_dict() if lm_metrics is not None else None,
        overall_task_pass_rate=overall_pass_rate,
        mean_repetition_rate=mean_rep,
        total_tasks_evaluated=total_tasks,
        category_summaries=[c.to_dict() for c in cat_summaries],
        failed_cases=failed_cases,
        performance_profile=perf.to_dict(),
        comparison_with_previous=comparison,
        release_gate=gate_decision.to_dict(),
        methodology_and_limitations=CATEGORY_METHODOLOGY_AND_LIMITATIONS,
        known_limitations=limitations,
    )
    report.save(config.output_dir)
    return report
