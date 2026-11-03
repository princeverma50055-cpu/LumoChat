from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List


@dataclass
class DriftAnalysisReport:
    psi_score: float
    jensen_shannon_divergence: float
    page_hinkley_drift_detected: bool
    drift_severity: str  # "none", "moderate_shift", "critical_drift_retrain_recommended"
    explanation: str


class StatisticalDriftDetector:
    """
    Detects input covariate shift and model confidence concept drift using
    Population Stability Index (PSI), Jensen-Shannon Divergence, and Page-Hinkley tests.
    """

    def __init__(self, ph_delta: float = 0.005, ph_lambda_threshold: float = 0.15) -> None:
        self.ph_delta = ph_delta
        self.ph_lambda = ph_lambda_threshold
        self._ph_count = 0
        self._ph_mean = 0.0
        self._ph_cumulative_sum = 0.0
        self._ph_min_cumulative = 0.0

    @staticmethod
    def compute_psi(baseline_probs: List[float], current_probs: List[float]) -> float:
        """Population Stability Index: sum( (P - Q) * ln(P / Q) ). PSI >= 0.25 indicates significant drift."""
        if len(baseline_probs) != len(current_probs) or not baseline_probs:
            raise ValueError("Baseline and current distributions must have equal non-zero length.")

        eps = 1e-6
        sum_b = sum(baseline_probs) or 1.0
        sum_c = sum(current_probs) or 1.0
        p_norm = [max(eps, x / sum_b) for x in baseline_probs]
        q_norm = [max(eps, y / sum_c) for y in current_probs]

        psi_val = sum((p - q) * math.log(p / q) for p, q in zip(p_norm, q_norm))
        return round(max(0.0, psi_val), 4)

    @staticmethod
    def compute_jensen_shannon_divergence(p_dist: List[float], q_dist: List[float]) -> float:
        """Symmetric Jensen-Shannon Divergence in bits [0.0, 1.0]."""
        eps = 1e-9
        sp = sum(p_dist) or 1.0
        sq = sum(q_dist) or 1.0
        p = [max(eps, x / sp) for x in p_dist]
        q = [max(eps, y / sq) for y in q_dist]
        m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]

        kl_pm = sum(pi * math.log2(pi / mi) for pi, mi in zip(p, m))
        kl_qm = sum(qi * math.log2(qi / mi) for qi, mi in zip(q, m))
        return round(min(1.0, max(0.0, 0.5 * (kl_pm + kl_qm))), 4)

    def update_page_hinkley(self, metric_value: float) -> bool:
        """Sequential Page-Hinkley test detecting abrupt downward shifts in model confidence/accuracy."""
        self._ph_count += 1
        self._ph_mean += (metric_value - self._ph_mean) / float(self._ph_count)
        # Track downward drift: accumulate (mean - value - delta)
        self._ph_cumulative_sum += (self._ph_mean - metric_value - self.ph_delta)
        self._ph_min_cumulative = min(self._ph_min_cumulative, self._ph_cumulative_sum)
        return (self._ph_cumulative_sum - self._ph_min_cumulative) > self.ph_lambda

    def evaluate_drift(
        self,
        baseline_distribution: List[float],
        current_distribution: List[float],
        recent_confidence_stream: List[float],
    ) -> DriftAnalysisReport:
        psi = self.compute_psi(baseline_distribution, current_distribution)
        jsd = self.compute_jensen_shannon_divergence(baseline_distribution, current_distribution)

        ph_triggered = False
        for conf in recent_confidence_stream:
            if self.update_page_hinkley(conf):
                ph_triggered = True

        if psi >= 0.25 or jsd >= 0.20 or ph_triggered:
            severity = "critical_drift_retrain_recommended"
        elif psi >= 0.10 or jsd >= 0.08:
            severity = "moderate_shift"
        else:
            severity = "none"

        return DriftAnalysisReport(
            psi_score=psi,
            jensen_shannon_divergence=jsd,
            page_hinkley_drift_detected=ph_triggered,
            drift_severity=severity,
            explanation=(
                f"PSI={psi:.3f}, JSD={jsd:.3f}, Page-Hinkley={ph_triggered} -> {severity}."
            ),
        )
