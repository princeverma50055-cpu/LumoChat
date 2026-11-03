from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelHealthScorecard:
    model_slug: str
    availability_ratio: float
    slo_target: float
    error_budget_remaining_pct: float
    error_budget_burn_rate: float
    health_state: str  # "HEALTHY", "DEGRADED_FAST_BURN", "CRITICAL_SLO_BREACH"


class ModelHealthMonitor:
    """
    Evaluates per-model availability SLOs (default 99.5%) and Google SRE
    Error Budget burn rates.
    """

    def __init__(self, slo_target: float = 0.995) -> None:
        self.slo_target = slo_target

    def evaluate_model_health(
        self,
        model_slug: str,
        total_requests: int,
        failed_requests: int,
    ) -> ModelHealthScorecard:
        n = max(1, total_requests)
        error_rate = failed_requests / float(n)
        avail = round(1.0 - error_rate, 5)

        allowed_error_budget = max(1e-6, 1.0 - self.slo_target)
        burn_rate = round(error_rate / allowed_error_budget, 2)
        remaining_pct = round(
            max(0.0, (1.0 - (error_rate / allowed_error_budget)) * 100.0), 2
        )

        # Google SRE multi-burn threshold: burn_rate >= 14.4 exhausts monthly budget in 2 days
        if burn_rate >= 14.4 or avail < self.slo_target:
            state = "CRITICAL_SLO_BREACH"
        elif burn_rate >= 3.0:
            state = "DEGRADED_FAST_BURN"
        else:
            state = "HEALTHY"

        return ModelHealthScorecard(
            model_slug=model_slug,
            availability_ratio=avail,
            slo_target=self.slo_target,
            error_budget_remaining_pct=remaining_pct,
            error_budget_burn_rate=burn_rate,
            health_state=state,
        )
