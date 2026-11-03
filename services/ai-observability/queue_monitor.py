from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QueueingTheoryTelemetry:
    arrival_rate_rps: float          # lambda
    service_rate_per_worker_rps: float  # mu
    num_workers: int                 # c
    utilization_rho: float           # rho = lambda / (c * mu)
    current_queue_depth: int
    littles_law_expected_concurrency: float
    kingman_estimated_wait_ms: float
    recommend_autoscale_up: bool
    recommend_load_shedding: bool


class InferenceQueueMonitor:
    """
    Models inference request queues using Little's Law (L = lambda * W) and
    Kingman's G/G/c waiting-time approximation to trigger autoscaling and load shedding.
    """

    def analyze_queue_state(
        self,
        arrival_rate_rps: float,
        mean_service_time_ms: float,
        num_workers: int = 4,
        current_queue_depth: int = 0,
        arrival_cv_squared: float = 1.0,  # Coefficient of variation squared c_a^2
        service_cv_squared: float = 1.2,  # Token-length variance c_s^2
    ) -> QueueingTheoryTelemetry:
        tau_sec = max(1e-3, mean_service_time_ms / 1000.0)
        mu = 1.0 / tau_sec
        capacity_rps = max(1e-3, num_workers * mu)
        rho = min(0.995, arrival_rate_rps / capacity_rps)

        # Kingman's approximation scaled by multi-server factor 1 / c
        congestion_factor = (rho / max(0.005, 1.0 - rho))
        variability_factor = 0.5 * (arrival_cv_squared + service_cv_squared)
        expected_wait_sec = congestion_factor * variability_factor * (tau_sec / float(max(1, num_workers)))
        wait_ms = round(expected_wait_sec * 1000.0, 2)

        total_sojourn_sec = expected_wait_sec + tau_sec
        littles_l = round(arrival_rate_rps * total_sojourn_sec, 2)

        autoscale = rho >= 0.78 or current_queue_depth >= (num_workers * 3)
        shed_load = rho >= 0.94 or wait_ms >= 2500.0

        return QueueingTheoryTelemetry(
            arrival_rate_rps=round(arrival_rate_rps, 2),
            service_rate_per_worker_rps=round(mu, 2),
            num_workers=num_workers,
            utilization_rho=round(rho, 4),
            current_queue_depth=current_queue_depth,
            littles_law_expected_concurrency=littles_l,
            kingman_estimated_wait_ms=wait_ms,
            recommend_autoscale_up=autoscale,
            recommend_load_shedding=shed_load,
        )
