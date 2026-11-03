from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict

try:  # dual-import-guard
    from .cognitive_architecture import CognitivePhase, GlobalWorkspaceState
except ImportError:
    from cognitive_architecture import CognitivePhase, GlobalWorkspaceState


@dataclass
class ConfidenceReport:
    raw_score: float
    calibrated_confidence: float
    confidence_band: str  # "very_high", "high", "moderate", "low"
    component_scores: Dict[str, float]


class ConfidenceEstimator:
    """Bayesian & temperature-scaled confidence estimator across all cognitive modules."""

    def __init__(self, calibration_temperature: float = 1.15):
        self.temperature = max(0.1, calibration_temperature)

    def estimate_confidence(self, state: GlobalWorkspaceState) -> ConfidenceReport:
        start_t = time.perf_counter()

        # 1. Extract component signals
        logic_score = (
            float(state.logical_proofs[-1].get("logic_score", 0.92))
            if state.logical_proofs
            else 0.92
        )
        verification_score = float(
            state.verification_report.get("overall_verification_score", 0.94)
        )
        decision_score = float(
            state.selected_decision.get("topsis_score", 0.88)
        )
        uncertainty_total = float(
            state.uncertainty_report.get("total_uncertainty", 0.15)
        )
        certainty_signal = max(0.0, 1.0 - uncertainty_total)

        reasoning_score = (
            float(state.reasoning_chains[-1].get("chain_confidence", 0.89))
            if state.reasoning_chains
            else 0.89
        )

        components = {
            "logical_consistency": round(logic_score, 4),
            "answer_verification": round(verification_score, 4),
            "decision_optimality": round(decision_score, 4),
            "reasoning_coherence": round(reasoning_score, 4),
            "epistemic_certainty": round(certainty_signal, 4),
        }

        # Weighted linear combination
        raw_score = (
            0.25 * logic_score
            + 0.25 * verification_score
            + 0.15 * decision_score
            + 0.15 * reasoning_score
            + 0.20 * certainty_signal
        )
        raw_score = round(min(0.995, max(0.05, raw_score)), 4)

        # Temperature-scaled logit calibration
        calibrated = self._temperature_scale_probability(raw_score, self.temperature)

        if calibrated >= 0.88:
            band = "very_high"
        elif calibrated >= 0.75:
            band = "high"
        elif calibrated >= 0.55:
            band = "moderate"
        else:
            band = "low"

        report = ConfidenceReport(
            raw_score=raw_score,
            calibrated_confidence=calibrated,
            confidence_band=band,
            component_scores=components,
        )

        state.confidence_report = {
            "raw_score": raw_score,
            "calibrated_confidence": calibrated,
            "confidence_band": band,
            "components": components,
        }

        elapsed_ms = (time.perf_counter() - start_t) * 1000
        state.record_trace(
            phase=CognitivePhase.COMPLETED,
            module="ConfidenceEstimator",
            summary=f"Calibrated confidence={calibrated:.3f} ({band})",
            latency_ms=elapsed_ms,
            artifacts=state.confidence_report,
        )
        return report

    @staticmethod
    def _temperature_scale_probability(p: float, temperature: float) -> float:
        p_clamped = min(0.999, max(0.001, p))
        logit = math.log(p_clamped / (1.0 - p_clamped))
        scaled_logit = logit / temperature
        calibrated = 1.0 / (1.0 + math.exp(-scaled_logit))
        return round(calibrated, 4)
