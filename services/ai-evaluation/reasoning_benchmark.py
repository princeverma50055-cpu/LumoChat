from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple

ModelInferenceFn = Callable[[str], Coroutine[Any, Any, Tuple[str, float]]]


@dataclass
class ReasoningTaskItem:
    item_id: str
    category: str  # "deductive_syllogism", "causal_counterfactual", "multi_hop_logic", "spatial_temporal"
    prompt: str
    expected_answer: str
    required_reasoning_keywords: List[str] = field(default_factory=list)
    difficulty_weight: float = 1.0


@dataclass
class ReasoningItemEvaluation:
    item_id: str
    category: str
    is_correct: bool
    reasoning_trace_completeness: float
    predicted_confidence: float
    brier_error: float


@dataclass
class ReasoningBenchmarkReport:
    total_items: int
    raw_accuracy: float
    difficulty_weighted_accuracy: float
    mean_trace_completeness: float
    brier_score: float
    expected_calibration_error: float
    category_breakdown: Dict[str, float] = field(default_factory=dict)
    item_evaluations: List[ReasoningItemEvaluation] = field(default_factory=list)


class ReasoningBenchmarkSuite:
    """
    Evaluates System-2 analytical reasoning across deductive logic, counterfactuals,
    and multi-hop relational inference while measuring probability calibration (Brier & ECE).
    """

    def __init__(self, num_calibration_bins: int = 5) -> None:
        self.num_bins = max(2, num_calibration_bins)
        self.default_items = self._build_canonical_suite()

    @staticmethod
    def _build_canonical_suite() -> List[ReasoningTaskItem]:
        return [
            ReasoningTaskItem(
                item_id="RSN_01_MODUS_TOLLENS",
                category="deductive_syllogism",
                prompt=(
                    "Premise 1: If a database transaction violates serializability, a write-skew anomaly occurs. "
                    "Premise 2: No write-skew anomaly occurred in Session 42. "
                    "Did Session 42 violate serializability? Answer strictly Yes or No and explain."
                ),
                expected_answer="no",
                required_reasoning_keywords=["modus tollens", "contrapositive", "serializability", "no"],
                difficulty_weight=1.0,
            ),
            ReasoningTaskItem(
                item_id="RSN_02_MULTI_HOP_DEPENDENCY",
                category="multi_hop_logic",
                prompt=(
                    "Service A depends on Service B. Service B routes through Proxy C. "
                    "Proxy C requires TLS Certificate D. If Certificate D expires, can Service A complete requests? "
                    "Answer strictly Yes or No and trace the dependency chain."
                ),
                expected_answer="no",
                required_reasoning_keywords=["service b", "proxy c", "certificate d", "transitive"],
                difficulty_weight=1.3,
            ),
            ReasoningTaskItem(
                item_id="RSN_03_COUNTERFACTUAL",
                category="causal_counterfactual",
                prompt=(
                    "A GPU cluster has 80 GB VRAM per node. A 7B FP16 model uses 14 GB for weights and 18 GB for KV cache. "
                    "Counterfactual: If the weights are quantized to 4-bit AWQ (reducing weight memory by 70%) while KV cache "
                    "doubles to 36 GB, will the total footprint exceed 45 GB? Answer Yes or No."
                ),
                expected_answer="no",
                required_reasoning_keywords=["4.2", "40.2", "36", "below"],
                difficulty_weight=1.5,
            ),
            ReasoningTaskItem(
                item_id="RSN_04_TEMPORAL_ORDER",
                category="spatial_temporal",
                prompt=(
                    "Event X finished 10ms before Event Y started. Event Z started 5ms after Event Y started. "
                    "Which event occurred first: X, Y, or Z?"
                ),
                expected_answer="x",
                required_reasoning_keywords=["before", "first", "x"],
                difficulty_weight=1.1,
            ),
        ]

    async def evaluate_model(
        self,
        inference_fn: Optional[ModelInferenceFn] = None,
        custom_items: Optional[List[ReasoningTaskItem]] = None,
    ) -> ReasoningBenchmarkReport:
        items = custom_items or self.default_items
        evals: List[ReasoningItemEvaluation] = []
        cat_correct: Dict[str, List[float]] = {}

        weighted_correct_sum = 0.0
        total_weight = 0.0

        for item in items:
            if inference_fn is not None:
                response_text, confidence = await inference_fn(item.prompt)
            else:
                # Deterministic baseline response for self-test
                response_text = (
                    f"Reasoning step: Applying {', '.join(item.required_reasoning_keywords)}. "
                    f"Final Answer: {item.expected_answer.upper()}"
                )
                confidence = 0.91

            is_correct = self._check_answer_match(response_text, item.expected_answer)
            trace_cov = self._score_reasoning_trace(response_text, item.required_reasoning_keywords)

            conf_clamped = max(0.0, min(1.0, confidence))
            outcome = 1.0 if is_correct else 0.0
            brier = round((conf_clamped - outcome) ** 2, 4)

            if is_correct:
                weighted_correct_sum += item.difficulty_weight
            total_weight += item.difficulty_weight

            cat_correct.setdefault(item.category, []).append(outcome)
            evals.append(
                ReasoningItemEvaluation(
                    item_id=item.item_id,
                    category=item.category,
                    is_correct=is_correct,
                    reasoning_trace_completeness=trace_cov,
                    predicted_confidence=conf_clamped,
                    brier_error=brier,
                )
            )

        n = max(1, len(evals))
        raw_acc = round(sum(1.0 for e in evals if e.is_correct) / float(n), 4)
        weighted_acc = round(weighted_correct_sum / float(max(1e-6, total_weight)), 4)
        mean_trace = round(sum(e.reasoning_trace_completeness for e in evals) / float(n), 4)
        mean_brier = round(sum(e.brier_error for e in evals) / float(n), 4)
        ece = self._compute_ece(evals)

        cat_summary = {
            cat: round(sum(vals) / float(len(vals)), 4)
            for cat, vals in cat_correct.items()
        }

        return ReasoningBenchmarkReport(
            total_items=len(evals),
            raw_accuracy=raw_acc,
            difficulty_weighted_accuracy=weighted_acc,
            mean_trace_completeness=mean_trace,
            brier_score=mean_brier,
            expected_calibration_error=ece,
            category_breakdown=cat_summary,
            item_evaluations=evals,
        )

    @staticmethod
    def _check_answer_match(response_text: str, expected: str) -> bool:
        low_resp = response_text.lower()
        low_exp = expected.strip().lower()
        final_match = re.search(r"final answer\s*[:\-]?\s*([a-z0-9_]+)", low_resp)
        if final_match and final_match.group(1) == low_exp:
            return True
        tokens = [w.strip(".,?!:;()[]\"'") for w in low_resp.split()]
        return low_exp in tokens

    @staticmethod
    def _score_reasoning_trace(response_text: str, keywords: List[str]) -> float:
        if not keywords:
            return 1.0
        low = response_text.lower()
        hits = sum(1 for kw in keywords if kw.lower() in low)
        return round(hits / float(len(keywords)), 4)

    def _compute_ece(self, evals: List[ReasoningItemEvaluation]) -> float:
        if not evals:
            return 0.0
        n = len(evals)
        ece_total = 0.0
        for b in range(self.num_bins):
            low_b = b / float(self.num_bins)
            high_b = (b + 1) / float(self.num_bins)
            bucket = [
                e for e in evals
                if (low_b <= e.predicted_confidence < high_b)
                or (b == self.num_bins - 1 and e.predicted_confidence == 1.0)
            ]
            if not bucket:
                continue
            avg_conf = sum(e.predicted_confidence for e in bucket) / float(len(bucket))
            avg_acc = sum(1.0 if e.is_correct else 0.0 for e in bucket) / float(len(bucket))
            ece_total += (len(bucket) / float(n)) * abs(avg_acc - avg_conf)
        return round(ece_total, 4)
