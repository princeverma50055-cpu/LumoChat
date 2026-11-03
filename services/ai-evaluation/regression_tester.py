from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class MetricRegressionVerdict:
    metric_name: str
    baseline_mean: float
    candidate_mean: float
    relative_delta_pct: float
    welch_t_statistic: float
    cohens_d_effect_size: float
    is_statistically_significant_regression: bool


@dataclass
class ReleaseGateRegressionReport:
    release_approved: bool
    blocking_regressions: List[str] = field(default_factory=list)
    metric_verdicts: List[MetricRegressionVerdict] = field(default_factory=list)


class StatisticalRegressionTester:
    """
    Runs Welch's two-sample t-test and Cohen's d effect size analysis to prevent
    statistically significant quality regressions or latency spikes from reaching production.
    """

    def __init__(
        self,
        critical_t_value: float = 1.96,  # 95% confidence level two-tailed threshold
        max_allowed_accuracy_drop_pct: float = 1.5,
        max_allowed_latency_increase_pct: float = 15.0,
    ) -> None:
        self.critical_t = critical_t_value
        self.max_acc_drop_pct = max_allowed_accuracy_drop_pct
        self.max_lat_inc_pct = max_allowed_latency_increase_pct

    def evaluate_release_gate(
        self,
        baseline_metrics: Dict[str, List[float]],
        candidate_metrics: Dict[str, List[float]],
        higher_is_better_map: Dict[str, bool] | None = None,
    ) -> ReleaseGateRegressionReport:
        direction_map = higher_is_better_map or {}
        verdicts: List[MetricRegressionVerdict] = []
        blocking: List[str] = []

        for metric_name, base_samples in baseline_metrics.items():
            cand_samples = candidate_metrics.get(metric_name, [])
            if not base_samples or not cand_samples:
                continue

            higher_better = direction_map.get(
                metric_name, not ("latency" in metric_name.lower() or "loss" in metric_name.lower())
            )
            verdict = self._compare_distributions(
                metric_name, base_samples, cand_samples, higher_better
            )
            verdicts.append(verdict)
            if verdict.is_statistically_significant_regression:
                blocking.append(
                    f"{metric_name}: {verdict.baseline_mean:.4f} -> {verdict.candidate_mean:.4f} "
                    f"({verdict.relative_delta_pct:+.2f}%, t={verdict.welch_t_statistic:.2f})"
                )

        return ReleaseGateRegressionReport(
            release_approved=(len(blocking) == 0),
            blocking_regressions=blocking,
            metric_verdicts=verdicts,
        )

    def _compare_distributions(
        self,
        metric_name: str,
        base: List[float],
        cand: List[float],
        higher_is_better: bool,
    ) -> MetricRegressionVerdict:
        n1, n2 = len(base), len(cand)
        m1 = sum(base) / float(n1)
        m2 = sum(cand) / float(n2)

        v1 = sum((x - m1) ** 2 for x in base) / float(max(1, n1 - 1)) if n1 > 1 else 1e-6
        v2 = sum((y - m2) ** 2 for y in cand) / float(max(1, n2 - 1)) if n2 > 1 else 1e-6

        se = math.sqrt((v1 / float(n1)) + (v2 / float(n2))) or 1e-6
        t_stat = (m2 - m1) / se

        pooled_sd = math.sqrt((v1 + v2) / 2.0) or 1e-6
        cohens_d = (m2 - m1) / pooled_sd
        rel_delta_pct = ((m2 - m1) / max(1e-6, abs(m1))) * 100.0

        if higher_is_better:
            degraded = (rel_delta_pct < -self.max_acc_drop_pct) and (t_stat < -self.critical_t)
        else:
            degraded = (rel_delta_pct > self.max_lat_inc_pct) and (t_stat > self.critical_t)

        return MetricRegressionVerdict(
            metric_name=metric_name,
            baseline_mean=round(m1, 4),
            candidate_mean=round(m2, 4),
            relative_delta_pct=round(rel_delta_pct, 2),
            welch_t_statistic=round(t_stat, 4),
            cohens_d_effect_size=round(cohens_d, 4),
            is_statistically_significant_regression=degraded,
        )
