from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import List

try:  # dual-import-guard
    from .cognitive_architecture import CognitivePhase, GlobalWorkspaceState
except ImportError:
    from cognitive_architecture import CognitivePhase, GlobalWorkspaceState


@dataclass
class UncertaintyReport:
    epistemic_uncertainty: float   # Lack of factual/RAG knowledge
    aleatoric_uncertainty: float   # Inherent query ambiguity / branch entropy
    total_uncertainty: float
    hedge_ratio: float
    requires_clarification: bool
    clarification_questions: List[str] = field(default_factory=list)
    risk_level: str = "low"  # "low", "moderate", "high"


class UncertaintyDetector:
    """Detects epistemic and aleatoric uncertainty using Shannon entropy and linguistic hedge analysis."""

    HEDGE_WORDS = {
        "maybe", "perhaps", "possibly", "might", "could", "unclear",
        "unsure", "probably", "presumably", "speculate", "guess", "roughly",
    }

    def analyze_uncertainty(self, state: GlobalWorkspaceState, response_text: str) -> UncertaintyReport:
        start_t = time.perf_counter()

        hedge_ratio = self._compute_hedge_ratio(response_text)
        branch_entropy = self._compute_candidate_entropy(state)
        epistemic = self._estimate_epistemic_uncertainty(state, hedge_ratio)
        aleatoric = self._estimate_aleatoric_uncertainty(state, branch_entropy)

        total_u = round(min(1.0, 0.60 * epistemic + 0.40 * aleatoric), 4)
        requires_clarification = total_u >= 0.68

        if total_u < 0.30:
            risk = "low"
        elif total_u < 0.65:
            risk = "moderate"
        else:
            risk = "high"

        clarifications: List[str] = []
        if requires_clarification:
            clarifications.append(
                f"Could you specify the target environment or constraints for '{state.normalized_intent[:60]}'?"
            )

        report = UncertaintyReport(
            epistemic_uncertainty=epistemic,
            aleatoric_uncertainty=aleatoric,
            total_uncertainty=total_u,
            hedge_ratio=hedge_ratio,
            requires_clarification=requires_clarification,
            clarification_questions=clarifications,
            risk_level=risk,
        )

        state.uncertainty_report = {
            "epistemic_uncertainty": epistemic,
            "aleatoric_uncertainty": aleatoric,
            "total_uncertainty": total_u,
            "hedge_ratio": hedge_ratio,
            "risk_level": risk,
            "requires_clarification": requires_clarification,
            "clarification_questions": clarifications,
        }

        elapsed_ms = (time.perf_counter() - start_t) * 1000
        state.record_trace(
            phase=CognitivePhase.VERIFICATION,
            module="UncertaintyDetector",
            summary=f"Uncertainty={total_u:.3f} (epistemic={epistemic:.2f}, aleatoric={aleatoric:.2f}, risk={risk})",
            latency_ms=elapsed_ms,
            artifacts=state.uncertainty_report,
        )
        return report

    def _compute_hedge_ratio(self, text: str) -> float:
        words = [ re.sub(r"[^a-z]", "", w.lower()) for w in text.split() ]
        words = [ w for w in words if w ]
        if not words:
            return 0.0
        hedges = sum(1 for w in words if w in self.HEDGE_WORDS)
        return round(min(1.0, (hedges / float(len(words))) * 15.0), 4)

    @staticmethod
    def _compute_candidate_entropy(state: GlobalWorkspaceState) -> float:
        """Computes normalized Shannon entropy across candidate solution Q-values."""
        cands = state.candidate_solutions
        if len(cands) < 2:
            return 0.12

        q_vals = [max(0.01, float(c.get("q_value", 0.5))) for c in cands]
        exp_vals = [math.exp(q * 4.0) for q in q_vals]
        total_exp = sum(exp_vals)
        probs = [v / total_exp for v in exp_vals]

        entropy = -sum(p * math.log(p + 1e-12) for p in probs)
        max_entropy = math.log(len(probs))
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
        # Invert slightly when top candidates are all high-confidence
        mean_q = sum(q_vals) / len(q_vals)
        return round(min(1.0, normalized_entropy * (1.15 - mean_q)), 4)

    @staticmethod
    def _estimate_epistemic_uncertainty(state: GlobalWorkspaceState, hedge_ratio: float) -> float:
        mem_count = len(state.working_memory)
        memory_coverage_gap = 0.35 if mem_count <= 1 else max(0.05, 0.25 - (mem_count * 0.03))
        ver_score = float(state.verification_report.get("overall_verification_score", 0.95))
        ver_penalty = (1.0 - ver_score) * 0.50
        return round(min(1.0, memory_coverage_gap + hedge_ratio * 0.40 + ver_penalty), 4)

    @staticmethod
    def _estimate_aleatoric_uncertainty(state: GlobalWorkspaceState, branch_entropy: float) -> float:
        word_count = len(state.raw_query.split())
        underspecified_penalty = 0.25 if word_count < 4 else 0.05
        return round(min(1.0, 0.55 * branch_entropy + underspecified_penalty), 4)
