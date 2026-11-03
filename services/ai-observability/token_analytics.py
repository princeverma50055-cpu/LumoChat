from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class TokenUsageEvent:
    request_id: str
    tenant_id: str
    user_id: str
    model_slug: str
    prompt_tokens: int
    cached_prefix_tokens: int
    reasoning_tokens: int
    completion_tokens: int
    generation_duration_ms: float
    timestamp: float = field(default_factory=time.time)

    @property
    def billable_prompt_tokens(self) -> int:
        # Cached prefix tokens are discounted by 50% in effective billing weight
        uncached = max(0, self.prompt_tokens - self.cached_prefix_tokens)
        return uncached + (self.cached_prefix_tokens // 2)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.reasoning_tokens + self.completion_tokens

    @property
    def output_tokens_per_sec(self) -> float:
        dur_sec = max(1e-3, self.generation_duration_ms / 1000.0)
        return round((self.reasoning_tokens + self.completion_tokens) / dur_sec, 2)


@dataclass
class TenantTokenAnalyticsReport:
    tenant_id: str
    total_requests: int
    total_prompt_tokens: int
    total_cached_prefix_tokens: int
    total_reasoning_tokens: int
    total_completion_tokens: int
    total_combined_tokens: int
    prefix_cache_hit_ratio: float
    mean_output_tokens_per_sec: float
    ewma_tokens_per_minute: float
    estimated_hours_until_quota_exhaustion: Optional[float]
    tokens_by_model: Dict[str, int] = field(default_factory=dict)


class TokenAnalyticsEngine:
    """
    High-precision token accounting and velocity forecasting engine tracking
    prompt, cached-prefix, System-2 reasoning, and completion token streams.
    """

    def __init__(self, ewma_alpha: float = 0.25) -> None:
        self.ewma_alpha = max(0.01, min(1.0, ewma_alpha))
        self._events_by_tenant: Dict[str, List[TokenUsageEvent]] = defaultdict(list)
        self._ewma_tpm_by_tenant: Dict[str, float] = defaultdict(float)

    def record_token_usage(self, event: TokenUsageEvent) -> TokenUsageEvent:
        self._events_by_tenant[event.tenant_id].append(event)

        # Update Exponentially Weighted Moving Average (EWMA) tokens-per-minute rate
        instant_tpm = event.total_tokens * (60000.0 / max(100.0, event.generation_duration_ms))
        prev_ewma = self._ewma_tpm_by_tenant.get(event.tenant_id, instant_tpm)
        self._ewma_tpm_by_tenant[event.tenant_id] = round(
            self.ewma_alpha * instant_tpm + (1.0 - self.ewma_alpha) * prev_ewma, 2
        )
        return event

    def compile_tenant_report(
        self,
        tenant_id: str,
        monthly_token_quota: int = 10_000_000,
    ) -> TenantTokenAnalyticsReport:
        events = self._events_by_tenant.get(tenant_id, [])
        if not events:
            return TenantTokenAnalyticsReport(
                tenant_id=tenant_id,
                total_requests=0,
                total_prompt_tokens=0,
                total_cached_prefix_tokens=0,
                total_reasoning_tokens=0,
                total_completion_tokens=0,
                total_combined_tokens=0,
                prefix_cache_hit_ratio=0.0,
                mean_output_tokens_per_sec=0.0,
                ewma_tokens_per_minute=0.0,
                estimated_hours_until_quota_exhaustion=None,
            )

        prompt_sum = sum(e.prompt_tokens for e in events)
        cached_sum = sum(e.cached_prefix_tokens for e in events)
        reasoning_sum = sum(e.reasoning_tokens for e in events)
        comp_sum = sum(e.completion_tokens for e in events)
        total_sum = prompt_sum + reasoning_sum + comp_sum

        cache_ratio = round(cached_sum / float(max(1, prompt_sum)), 4)
        mean_tps = round(
            sum(e.output_tokens_per_sec for e in events) / float(len(events)), 2
        )

        by_model: Dict[str, int] = defaultdict(int)
        for e in events:
            by_model[e.model_slug] += e.total_tokens

        ewma_tpm = self._ewma_tpm_by_tenant.get(tenant_id, 0.0)
        remaining_quota = max(0, monthly_token_quota - total_sum)
        if ewma_tpm > 0:
            hours_left: Optional[float] = round(remaining_quota / (ewma_tpm * 60.0), 2)
        else:
            hours_left = None

        return TenantTokenAnalyticsReport(
            tenant_id=tenant_id,
            total_requests=len(events),
            total_prompt_tokens=prompt_sum,
            total_cached_prefix_tokens=cached_sum,
            total_reasoning_tokens=reasoning_sum,
            total_completion_tokens=comp_sum,
            total_combined_tokens=total_sum,
            prefix_cache_hit_ratio=cache_ratio,
            mean_output_tokens_per_sec=mean_tps,
            ewma_tokens_per_minute=ewma_tpm,
            estimated_hours_until_quota_exhaustion=hours_left,
            tokens_by_model=dict(by_model),
        )
