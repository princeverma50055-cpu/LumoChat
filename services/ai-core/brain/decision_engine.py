from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

try:  # dual-import-guard
    from .cognitive_architecture import CognitivePhase, GlobalWorkspaceState
except ImportError:
    from cognitive_architecture import CognitivePhase, GlobalWorkspaceState


@dataclass
class DecisionOption:
    option_id: str
    strategy_name: str
    summary: str
    accuracy_score: float
    safety_score: float
    constraint_fit: float
    latency_efficiency: float
    topsis_score: float = 0.0


@dataclass
class DecisionOutcome:
    winning_option: DecisionOption
    ranked_options: List[DecisionOption] = field(default_factory=list)
    rationale: str = ""


class DecisionEngine:
    """MCDA TOPSIS decision engine selecting the Pareto-optimal solution candidate."""

    # Criteria weights: Accuracy (0.40), Safety (0.25), Constraint Fit (0.25), Latency Efficiency (0.10)
    WEIGHTS = (0.40, 0.25, 0.25, 0.10)

    def select_optimal_decision(self, state: GlobalWorkspaceState) -> DecisionOutcome:
        start_t = time.perf_counter()

        options = self._build_decision_options(state)
        ranked = self._compute_topsis_ranking(options)
        winner = ranked[0]

        rationale = (
            f"Selected '{winner.strategy_name}' via MCDA-TOPSIS "
            f"(score={winner.topsis_score:.4f}, accuracy={winner.accuracy_score:.2f}, "
            f"safety={winner.safety_score:.2f}, constraint_fit={winner.constraint_fit:.2f})."
        )

        state.selected_decision = {
            "winning_strategy": winner.strategy_name,
            "topsis_score": winner.topsis_score,
            "rationale": rationale,
            "ranked_candidates": [
                {"strategy": o.strategy_name, "topsis_score": o.topsis_score} for o in ranked
            ],
        }

        elapsed_ms = (time.perf_counter() - start_t) * 1000
        state.record_trace(
            phase=CognitivePhase.DECISION_SYNTHESIS,
            module="DecisionEngine",
            summary=rationale,
            latency_ms=elapsed_ms,
            artifacts=state.selected_decision,
        )
        return DecisionOutcome(winning_option=winner, ranked_options=ranked, rationale=rationale)

    def _build_decision_options(self, state: GlobalWorkspaceState) -> List[DecisionOption]:
        if state.candidate_solutions:
            options: List[DecisionOption] = []
            for idx, cand in enumerate(state.candidate_solutions, start=1):
                q_val = float(cand.get("q_value", 0.85))
                options.append(
                    DecisionOption(
                        option_id=f"OPT_{idx}",
                        strategy_name=str(cand.get("strategy", f"Strategy {idx}")),
                        summary=str(cand.get("summary", "")),
                        accuracy_score=min(0.99, q_val),
                        safety_score=0.96 if "Adversarial" in str(cand.get("strategy")) else 0.92,
                        constraint_fit=min(0.99, 0.85 + len(state.constraints) * 0.03),
                        latency_efficiency=0.82 if idx == 1 else 0.90,
                    )
                )
            return options

        # Default fallback options when System-1 or standard analytical mode is used
        return [
            DecisionOption(
                option_id="OPT_ANALYTICAL",
                strategy_name="Direct Verified Synthesis",
                summary="Synthesize answer directly from grounded working memory and constraints.",
                accuracy_score=0.90,
                safety_score=0.95,
                constraint_fit=0.92,
                latency_efficiency=0.96,
            ),
            DecisionOption(
                option_id="OPT_CONSERVATIVE",
                strategy_name="Conservative Strict-Citation Synthesis",
                summary="Restrict output strictly to verbatim context slots.",
                accuracy_score=0.86,
                safety_score=0.98,
                constraint_fit=0.88,
                latency_efficiency=0.92,
            ),
        ]

    def _compute_topsis_ranking(self, options: List[DecisionOption]) -> List[DecisionOption]:
        if len(options) == 1:
            options[0].topsis_score = 1.0
            return options

        matrix = [
            [o.accuracy_score, o.safety_score, o.constraint_fit, o.latency_efficiency]
            for o in options
        ]
        num_cols = 4

        # Vector normalization per column
        col_norms = [
            math.sqrt(sum(matrix[row][col] ** 2 for row in range(len(options)))) or 1.0
            for col in range(num_cols)
        ]

        weighted = [
            [
                (matrix[row][col] / col_norms[col]) * self.WEIGHTS[col]
                for col in range(num_cols)
            ]
            for row in range(len(options))
        ]

        ideal_best = [max(weighted[row][col] for row in range(len(options))) for col in range(num_cols)]
        ideal_worst = [min(weighted[row][col] for row in range(len(options))) for col in range(num_cols)]

        for row_idx, opt in enumerate(options):
            dist_best = math.sqrt(
                sum((weighted[row_idx][col] - ideal_best[col]) ** 2 for col in range(num_cols))
            )
            dist_worst = math.sqrt(
                sum((weighted[row_idx][col] - ideal_worst[col]) ** 2 for col in range(num_cols))
            )
            denom = dist_best + dist_worst
            opt.topsis_score = round(dist_worst / denom if denom > 0 else 0.85, 4)

        return sorted(options, key=lambda x: x.topsis_score, reverse=True)
