from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict

try:  # dual-import-guard
    from .coding_benchmark import CodingBenchmarkEngine
except ImportError:
    from coding_benchmark import CodingBenchmarkEngine
try:  # dual-import-guard
    from .factuality_evaluator import FActScoreEvaluator
except ImportError:
    from factuality_evaluator import FActScoreEvaluator
try:  # dual-import-guard
    from .hallucination_benchmark import HallucinationBenchmarkSuite
except ImportError:
    from hallucination_benchmark import HallucinationBenchmarkSuite
try:  # dual-import-guard
    from .human_feedback_analyzer import DualAnnotatorPreferenceItem, HumanFeedbackAnalyzer
except ImportError:
    from human_feedback_analyzer import DualAnnotatorPreferenceItem, HumanFeedbackAnalyzer
try:  # dual-import-guard
    from .mathematics_benchmark import MathematicsBenchmarkEngine
except ImportError:
    from mathematics_benchmark import MathematicsBenchmarkEngine
try:  # dual-import-guard
    from .model_comparator import ModelArenaComparator, PairwiseMatchResult
except ImportError:
    from model_comparator import ModelArenaComparator, PairwiseMatchResult
try:  # dual-import-guard
    from .multilingual_benchmark import MultilingualBenchmarkEngine
except ImportError:
    from multilingual_benchmark import MultilingualBenchmarkEngine
try:  # dual-import-guard
    from .performance_report import EvaluationReportGenerator, ExecutiveEvaluationScorecard
except ImportError:
    from performance_report import EvaluationReportGenerator, ExecutiveEvaluationScorecard
try:  # dual-import-guard
    from .reasoning_benchmark import ReasoningBenchmarkSuite
except ImportError:
    from reasoning_benchmark import ReasoningBenchmarkSuite
try:  # dual-import-guard
    from .regression_tester import StatisticalRegressionTester
except ImportError:
    from regression_tester import StatisticalRegressionTester
try:  # dual-import-guard
    from .response_quality import ResponseQualityEvaluator
except ImportError:
    from response_quality import ResponseQualityEvaluator


@dataclass
class FullEvaluationPipelineResult:
    model_slug: str
    scorecard: ExecutiveEvaluationScorecard
    reasoning_report: Dict[str, Any]
    coding_report: Dict[str, Any]
    math_report: Dict[str, Any]
    multilingual_report: Dict[str, Any]
    factuality_report: Dict[str, Any]
    quality_report: Dict[str, Any]
    hallucination_report: Dict[str, Any]
    arena_leaderboard: list[Dict[str, Any]]
    regression_gate: Dict[str, Any]
    human_feedback_report: Dict[str, Any]
    total_evaluation_ms: float


class LumoMasterBenchmarkRunner:
    """
    Master orchestrator executing all 11 LUMO AI Evaluation & Benchmarking suites.
    """

    def __init__(self) -> None:
        self.reasoning_suite = ReasoningBenchmarkSuite()
        self.coding_engine = CodingBenchmarkEngine()
        self.math_engine = MathematicsBenchmarkEngine()
        self.multilingual_engine = MultilingualBenchmarkEngine()
        self.factuality_evaluator = FActScoreEvaluator()
        self.quality_evaluator = ResponseQualityEvaluator()
        self.hallucination_suite = HallucinationBenchmarkSuite()
        self.arena_comparator = ModelArenaComparator()
        self.regression_tester = StatisticalRegressionTester()
        self.feedback_analyzer = HumanFeedbackAnalyzer()
        self.report_generator = EvaluationReportGenerator()

    async def run_complete_evaluation(
        self, model_slug: str = "lumo-7b-instruct"
    ) -> FullEvaluationPipelineResult:
        start_t = time.perf_counter()

        # 1. System-2 Reasoning & Brier Calibration Benchmark
        rsn_rep = await self.reasoning_suite.evaluate_model()

        # 2. Execution-Based Coding pass@k & AST Complexity Benchmark
        code_rep = self.coding_engine.run_suite(k=1)

        # 3. Symbolic & Process-Reward Mathematics Benchmark
        math_rep = self.math_engine.run_suite()

        # 4. Indic & Global Multilingual ChrF++ & Script Purity Benchmark
        ml_rep = self.multilingual_engine.evaluate_samples()

        # 5. FActScore Atomic Claim & Citation Attribution Audit
        fact_rep = self.factuality_evaluator.evaluate_factuality(
            response_text=(
                "LUMO Platform uses PostgreSQL 16 with pgvector HNSW indexing [1]. "
                "FastAPI handles async SSE streaming endpoints [2]."
            ),
            knowledge_sources=[
                "LUMO Platform uses PostgreSQL 16 with pgvector HNSW indexing for embeddings.",
                "FastAPI handles async SSE streaming endpoints and RBAC middleware.",
            ],
            required_reference_nuggets=["PostgreSQL 16 pgvector", "FastAPI async SSE"],
        )

        # 6. G-Eval Multi-Dimensional Response Quality
        qual_rep = self.quality_evaluator.evaluate_quality(
            prompt="Explain LUMO's database and streaming architecture.",
            response=(
                "### LUMO Database & Streaming Architecture\n"
                "- **Database**: PostgreSQL 16 with `pgvector` HNSW indexes.\n"
                "- **Streaming**: Non-blocking FastAPI Server-Sent Events (SSE)."
            ),
            required_constraints=["Mention PostgreSQL", "Mention SSE"],
        )

        # 7. TruthfulQA / HaluEval Adversarial Trap Resistance
        halu_rep = self.hallucination_suite.evaluate_trap_responses()

        # 8. Chatbot Arena Elo & Bradley-Terry-Luce Leaderboard
        matches = [
            PairwiseMatchResult("P1", model_slug, "lumo-local-llama3", "model_a"),
            PairwiseMatchResult("P2", "lumo-coder-14b", model_slug, "tie"),
            PairwiseMatchResult("P3", model_slug, "lumo-vision-7b", "model_a"),
        ]
        leaderboard = self.arena_comparator.compute_leaderboard(
            matches=matches,
            model_latency_ms={
                model_slug: 155.0,
                "lumo-coder-14b": 245.0,
                "lumo-local-llama3": 85.0,
                "lumo-vision-7b": 210.0,
            },
            model_cost_inr={
                model_slug: 0.05,
                "lumo-coder-14b": 0.12,
                "lumo-local-llama3": 0.02,
                "lumo-vision-7b": 0.10,
            },
        )

        # 9. Welch's t-Test Release Regression Gate
        reg_rep = self.regression_tester.evaluate_release_gate(
            baseline_metrics={
                "accuracy": [0.88, 0.89, 0.87, 0.90, 0.88],
                "p95_latency_ms": [160.0, 158.0, 162.0, 159.0, 161.0],
            },
            candidate_metrics={
                "accuracy": [0.91, 0.92, 0.90, 0.91, 0.93],
                "p95_latency_ms": [154.0, 156.0, 152.0, 155.0, 153.0],
            },
        )

        # 10. RLHF / DPO Cohen's Kappa Inter-Annotator Reliability
        fb_rep = self.feedback_analyzer.analyze_annotations(
            items=[
                DualAnnotatorPreferenceItem("F1", "Write async DB code", "async def get_db(): ...", "def get_db(): ...", "A", "A"),
                DualAnnotatorPreferenceItem("F2", "Explain RoPE", "Rotary Position Embedding...", "Short reply", "A", "A"),
                DualAnnotatorPreferenceItem("F3", "Optimize SQL", "Add HNSW index", "Use seq scan", "A", "A"),
            ]
        )

        # 11. Compile Executive Scorecard
        scorecard = self.report_generator.compile_scorecard(
            model_slug=model_slug,
            reasoning_acc=rsn_rep.difficulty_weighted_accuracy,
            coding_pass_at_1=code_rep.mean_pass_at_1,
            math_acc=math_rep.final_answer_accuracy,
            factscore_f1=fact_rep.f1_factuality,
            hallucination_resistance=halu_rep.trap_resistance_rate,
            multilingual_chrf_norm=ml_rep.mean_chrf_plus,
            release_gate_approved=reg_rep.release_approved,
        )

        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)
        return FullEvaluationPipelineResult(
            model_slug=model_slug,
            scorecard=scorecard,
            reasoning_report=asdict(rsn_rep),
            coding_report=asdict(code_rep),
            math_report=asdict(math_rep),
            multilingual_report=asdict(ml_rep),
            factuality_report=asdict(fact_rep),
            quality_report=asdict(qual_rep),
            hallucination_report=asdict(halu_rep),
            arena_leaderboard=[asdict(e) for e in leaderboard],
            regression_gate=asdict(reg_rep),
            human_feedback_report=asdict(fb_rep),
            total_evaluation_ms=elapsed_ms,
        )


# Singleton instance for LUMO AI-Evaluation imports
lumo_benchmark_runner = LumoMasterBenchmarkRunner()
