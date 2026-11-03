from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ScheduledInferenceJob:
    job_id: str
    tenant_id: str
    tier: str  # "enterprise", "pro", "free"
    prompt_tokens: int
    slo_ttft_ms: float = 500.0
    arrival_ts: float = field(default_factory=time.time)

    def effective_priority(self, now: float, aging_rate_per_sec: float = 2.5) -> float:
        base = {"enterprise": 10.0, "pro": 6.0, "free": 3.0}.get(self.tier, 3.0)
        wait_sec = max(0.0, now - self.arrival_ts)
        aging_boost = wait_sec * aging_rate_per_sec
        # Short-job bias (Shortest-Remaining-Processing-Time heuristic)
        length_bonus = 2.0 / (1.0 + (self.prompt_tokens / 512.0))
        return round(base + aging_boost + length_bonus, 4)


class SLOInferenceScheduler:
    """
    Combines Deficit Round-Robin (DRR) per-tenant fairness with SLO-aware
    priority aging so no tenant starves and high-priority tiers meet TTFT targets.
    """

    def __init__(self, base_quantum_tokens: int = 1024) -> None:
        self.base_quantum = max(64, base_quantum_tokens)
        self.tenant_queues: Dict[str, List[ScheduledInferenceJob]] = {}
        self.tenant_deficits: Dict[str, int] = {}

    def submit_job(self, job: ScheduledInferenceJob) -> None:
        q = self.tenant_queues.setdefault(job.tenant_id, [])
        q.append(job)
        self.tenant_deficits.setdefault(job.tenant_id, 0)

    def pop_next_job(self, current_ts: Optional[float] = None) -> Optional[ScheduledInferenceJob]:
        now = current_ts if current_ts is not None else time.time()
        active_tenants = [t for t, q in self.tenant_queues.items() if q]
        if not active_tenants:
            return None

        # Sort each tenant's internal queue by effective priority + aging
        for t in active_tenants:
            self.tenant_queues[t].sort(
                key=lambda j: j.effective_priority(now), reverse=True
            )

        # Grant DRR quantum to active tenants and pick highest-priority eligible job
        best_tenant: Optional[str] = None
        best_score = -1.0

        for t in active_tenants:
            self.tenant_deficits[t] = min(
                self.base_quantum * 4, self.tenant_deficits.get(t, 0) + self.base_quantum
            )
            head_job = self.tenant_queues[t][0]
            score = head_job.effective_priority(now)
            if self.tenant_deficits[t] >= head_job.prompt_tokens:
                score += 5.0  # Eligible within current DRR quantum
            if score > best_score:
                best_score = score
                best_tenant = t

        assert best_tenant is not None
        selected = self.tenant_queues[best_tenant].pop(0)
        self.tenant_deficits[best_tenant] = max(
            0, self.tenant_deficits[best_tenant] - selected.prompt_tokens
        )
        if not self.tenant_queues[best_tenant]:
            self.tenant_queues.pop(best_tenant, None)

        return selected
