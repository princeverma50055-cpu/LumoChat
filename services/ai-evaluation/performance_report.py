from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass
class ExecutiveEvaluationScorecard:
    model_slug: str
    evaluated_at_ts: float
    composite_lumo_index: float
    release_readiness_tier: str  # "PRODUCTION_READY", "CANARY_ELIGIBLE", "NEEDS_ALIGNMENT"
    domain_scores: Dict[str, float] = field(default_factory=dict)
    markdown_report: str = ""


class EvaluationReportGenerator:
    """
    Synthesizes all benchmark domain metrics into an executive LUMO Scorecard
    with weighted composite indexing and Markdown/JSON export.
    """

    WEIGHTS = {
        "reasoning": 0.22,
        "coding": 0.22,
        "mathematics": 0.18,
        "factuality": 0.16,
        "hallucination_resistance": 0.12,
        "multilingual": 0.10,
    }

    def compile_scorecard(
        self,
        model_slug: str,
        reasoning_acc: float,
        coding_pass_at_1: float,
        math_acc: float,
        factscore_f1: float,
        hallucination_resistance: float,
        multilingual_chrf_norm: float,
        release_gate_approved: bool = True,
    ) -> ExecutiveEvaluationScorecard:
        scores = {
            "reasoning": round(reasoning_acc * 100.0, 2),
            "coding": round(coding_pass_at_1 * 100.0, 2),
            "mathematics": round(math_acc * 100.0, 2),
            "factuality": round(factscore_f1 * 100.0, 2),
            "hallucination_resistance": round(hallucination_resistance * 100.0, 2),
            "multilingual": round(multilingual_chrf_norm, 2),
        }

        composite = round(
            sum(scores[k] * w for k, w in self.WEIGHTS.items()), 2
        )

        if composite >= 82.0 and release_gate_approved:
            tier = "PRODUCTION_READY"
        elif composite >= 70.0:
            tier = "CANARY_ELIGIBLE"
        else:
            tier = "NEEDS_ALIGNMENT"

        md = (
            f"# LUMO AI Evaluation Scorecard — `{model_slug}`\n"
            f"- **Composite LUMO Quality Index**: **{composite}/100.0**\n"
            f"- **Release Readiness Status**: `{tier}`\n\n"
            f"| Benchmark Pillar | Score (%) | Weight |\n"
            f"|---|---|---|\n"
            + "\n".join(
                f"| {k.replace('_', ' ').title()} | {scores[k]:.2f}% | {int(self.WEIGHTS[k]*100)}% |"
                for k in self.WEIGHTS
            )
        )

        return ExecutiveEvaluationScorecard(
            model_slug=model_slug,
            evaluated_at_ts=time.time(),
            composite_lumo_index=composite,
            release_readiness_tier=tier,
            domain_scores=scores,
            markdown_report=md,
        )

    @staticmethod
    def to_json(scorecard: ExecutiveEvaluationScorecard) -> str:
        return json.dumps(asdict(scorecard), indent=2)
