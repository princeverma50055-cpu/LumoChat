"""LUMO Pro independent evaluation framework and model release gate."""

from __future__ import annotations

from lumo_foundation.evaluation.benchmarks import (
    BENCHMARK_CATEGORIES,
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
    RepetitionStats,
    compute_repetition_stats,
    evaluate_language_modeling,
    measure_peak_memory_mb,
)
from lumo_foundation.evaluation.release_gate import (
    GateCheckResult,
    ReleaseGateDecision,
    ReleaseGateThresholds,
    compare_with_previous_report,
    evaluate_release_gate,
)
from lumo_foundation.evaluation.run_evaluation import (
    EvaluationConfig,
    EvaluationReport,
    run_full_evaluation,
)

__all__ = [
    "LanguageModelingMetrics",
    "RepetitionStats",
    "PerformanceProfile",
    "compute_repetition_stats",
    "evaluate_language_modeling",
    "measure_peak_memory_mb",
    "BENCHMARK_CATEGORIES",
    "CATEGORY_METHODOLOGY_AND_LIMITATIONS",
    "EvalTask",
    "TaskEvalResult",
    "CategoryScoreSummary",
    "load_eval_tasks",
    "default_smoke_eval_tasks",
    "evaluate_benchmark_tasks",
    "ReleaseGateThresholds",
    "GateCheckResult",
    "ReleaseGateDecision",
    "evaluate_release_gate",
    "compare_with_previous_report",
    "EvaluationConfig",
    "EvaluationReport",
    "run_full_evaluation",
]
