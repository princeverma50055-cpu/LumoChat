from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List


@dataclass
class StreamingLatencyRecord:
    model_slug: str
    ttft_ms: float
    mean_itl_ms: float
    e2e_latency_ms: float
    output_tokens: int


@dataclass
class LatencyPercentileSummary:
    model_slug: str
    sample_count: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    e2e_p99_ms: float
    tail_amplification_ratio: float
    apdex_score: float


class StreamingLatencyTracker:
    """
    Tracks TTFT, ITL, and E2E latency quantiles and computes Apdex satisfaction
    scores: Apdex = (Satisfied + 0.5 * Tolerating) / Total.
    """

    def __init__(
        self,
        window_size: int = 500,
        apdex_target_ttft_ms: float = 250.0,
    ) -> None:
        self.window_size = max(10, window_size)
        self.apdex_t = apdex_target_ttft_ms
        self._records: Dict[str, Deque[StreamingLatencyRecord]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )

    def record_latency(
        self,
        model_slug: str,
        ttft_ms: float,
        mean_itl_ms: float,
        e2e_latency_ms: float,
        output_tokens: int = 64,
    ) -> None:
        self._records[model_slug].append(
            StreamingLatencyRecord(
                model_slug=model_slug,
                ttft_ms=max(0.1, ttft_ms),
                mean_itl_ms=max(0.1, mean_itl_ms),
                e2e_latency_ms=max(0.1, e2e_latency_ms),
                output_tokens=max(1, output_tokens),
            )
        )

    def get_model_latency_summary(self, model_slug: str) -> LatencyPercentileSummary:
        recs = list(self._records.get(model_slug, []))
        if not recs:
            return LatencyPercentileSummary(
                model_slug=model_slug,
                sample_count=0,
                ttft_p50_ms=0.0,
                ttft_p95_ms=0.0,
                ttft_p99_ms=0.0,
                itl_p50_ms=0.0,
                itl_p95_ms=0.0,
                itl_p99_ms=0.0,
                e2e_p50_ms=0.0,
                e2e_p95_ms=0.0,
                e2e_p99_ms=0.0,
                tail_amplification_ratio=1.0,
                apdex_score=1.0,
            )

        ttfts = sorted(r.ttft_ms for r in recs)
        itls = sorted(r.mean_itl_ms for r in recs)
        e2es = sorted(r.e2e_latency_ms for r in recs)

        ttft_p50 = self._percentile(ttfts, 50.0)
        ttft_p95 = self._percentile(ttfts, 95.0)
        ttft_p99 = self._percentile(ttfts, 99.0)

        e2e_p50 = self._percentile(e2es, 50.0)
        e2e_p99 = self._percentile(e2es, 99.0)
        tail_amp = round(e2e_p99 / max(1.0, e2e_p50), 2)

        # Apdex calculation on TTFT (Satisfied <= T, Tolerating <= 4T)
        satisfied = sum(1 for v in ttfts if v <= self.apdex_t)
        tolerating = sum(1 for v in ttfts if self.apdex_t < v <= (4.0 * self.apdex_t))
        apdex = round((satisfied + 0.5 * tolerating) / float(len(ttfts)), 4)

        return LatencyPercentileSummary(
            model_slug=model_slug,
            sample_count=len(recs),
            ttft_p50_ms=ttft_p50,
            ttft_p95_ms=ttft_p95,
            ttft_p99_ms=ttft_p99,
            itl_p50_ms=self._percentile(itls, 50.0),
            itl_p95_ms=self._percentile(itls, 95.0),
            itl_p99_ms=self._percentile(itls, 99.0),
            e2e_p50_ms=e2e_p50,
            e2e_p95_ms=self._percentile(e2es, 95.0),
            e2e_p99_ms=e2e_p99,
            tail_amplification_ratio=tail_amp,
            apdex_score=apdex,
        )

    @staticmethod
    def _percentile(sorted_vals: List[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        if len(sorted_vals) == 1:
            return round(sorted_vals[0], 2)
        rank = (pct / 100.0) * (len(sorted_vals) - 1)
        lo = int(math.floor(rank))
        hi = int(math.ceil(rank))
        weight = rank - lo
        val = sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight
        return round(val, 2)
