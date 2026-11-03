from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Tuple


@dataclass
class MemorySubsystemHealthReport:
    host_ram_used_mb: float
    host_ram_utilization_pct: float
    kv_cache_fragmentation_ratio: float
    pgvector_hnsw_cache_hit_ratio: float
    redis_evictions_per_sec: float
    rss_growth_slope_mb_per_min: float
    memory_leak_suspected: bool
    status: str  # "optimal", "cache_pressure", "leak_detected"


class SystemMemoryMonitor:
    """
    Monitors Host RAM, KV-cache fragmentation, pgvector buffer pool efficiency,
    and detects memory leaks via OLS linear regression over RSS history.
    """

    def __init__(
        self,
        total_host_ram_mb: float = 65536.0,
        leak_slope_threshold_mb_per_min: float = 25.0,
    ) -> None:
        self.total_ram_mb = total_host_ram_mb
        self.leak_threshold = leak_slope_threshold_mb_per_min
        self._rss_samples: Deque[Tuple[float, float]] = deque(maxlen=60)

    def record_rss_sample(
        self, rss_mb: float, timestamp: float | None = None
    ) -> None:
        now = timestamp if timestamp is not None else time.time()
        self._rss_samples.append((now, rss_mb))

    def evaluate_memory_health(
        self,
        kv_allocated_blocks: int = 180,
        kv_partially_filled_blocks: int = 12,
        pgvector_heap_hits: int = 9850,
        pgvector_disk_reads: int = 150,
        redis_evictions_per_sec: float = 0.0,
    ) -> MemorySubsystemHealthReport:
        current_rss = self._rss_samples[-1][1] if self._rss_samples else 12288.0
        ram_util = round((current_rss / self.total_ram_mb) * 100.0, 2)

        frag_ratio = round(
            kv_partially_filled_blocks / float(max(1, kv_allocated_blocks)), 4
        )
        pg_hit_ratio = round(
            pgvector_heap_hits / float(max(1, pgvector_heap_hits + pgvector_disk_reads)),
            4,
        )

        slope_mb_per_min = self._compute_ols_slope_mb_per_min()
        leak_suspected = (
            len(self._rss_samples) >= 5 and slope_mb_per_min >= self.leak_threshold
        )

        if leak_suspected:
            status = "leak_detected"
        elif ram_util >= 88.0 or pg_hit_ratio < 0.90:
            status = "cache_pressure"
        else:
            status = "optimal"

        return MemorySubsystemHealthReport(
            host_ram_used_mb=round(current_rss, 2),
            host_ram_utilization_pct=ram_util,
            kv_cache_fragmentation_ratio=frag_ratio,
            pgvector_hnsw_cache_hit_ratio=pg_hit_ratio,
            redis_evictions_per_sec=redis_evictions_per_sec,
            rss_growth_slope_mb_per_min=slope_mb_per_min,
            memory_leak_suspected=leak_suspected,
            status=status,
        )

    def _compute_ols_slope_mb_per_min(self) -> float:
        """Computes Ordinary Least Squares (OLS) slope d(RSS_MB) / d(minute)."""
        n = len(self._rss_samples)
        if n < 2:
            return 0.0

        t0 = self._rss_samples[0][0]
        xs = [(t - t0) / 60.0 for t, _ in self._rss_samples]
        ys = [rss for _, rss in self._rss_samples]

        mean_x = sum(xs) / float(n)
        mean_y = sum(ys) / float(n)

        num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        den = sum((x - mean_x) ** 2 for x in xs)
        if den <= 1e-9:
            return 0.0
        return round(num / den, 4)
