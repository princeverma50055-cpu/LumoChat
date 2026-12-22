"""Structured secret-redacted audit logging and inference operational monitoring."""

from __future__ import annotations

import json
import math
import threading
from collections import Counter, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lumo_foundation.utils.security import redact_secrets_from_text


@dataclass(frozen=True)
class AuditEvent:
    timestamp_utc: str
    event_type: str
    actor_id: str
    action: str
    outcome: str
    resource: str
    detail: str
    request_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LumoAuditLogger:
    """Append-only JSONL security & operational audit trail with automatic secret redaction."""

    def __init__(
        self,
        log_path: str | Path,
        extra_secrets: list[str] | None = None,
    ) -> None:
        self.log_path = Path(log_path).resolve()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._extra_secrets = list(extra_secrets or [])
        self._lock = threading.Lock()

    def record(
        self,
        *,
        event_type: str,
        actor_id: str,
        action: str,
        outcome: str,
        resource: str,
        detail: str = "",
        request_id: str | None = None,
    ) -> AuditEvent:
        safe_detail = redact_secrets_from_text(detail, extra_secrets=self._extra_secrets)
        safe_resource = redact_secrets_from_text(resource, extra_secrets=self._extra_secrets)
        event = AuditEvent(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            event_type=event_type,
            actor_id=actor_id,
            action=action,
            outcome=outcome,
            resource=safe_resource,
            detail=safe_detail,
            request_id=request_id,
        )
        line = json.dumps(event.to_dict(), sort_keys=True, ensure_ascii=False) + "\n"
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line)
        return event


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    val = sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac
    return round(val, 2)


class InferenceTelemetryMonitor:
    """Thread-safe rolling telemetry collector for self-hosted LUMO Pro serving."""

    def __init__(self, max_samples: int = 1000) -> None:
        self._lock = threading.Lock()
        self._latencies_ms: deque[float] = deque(maxlen=max_samples)
        self._ttfts_ms: deque[float] = deque(maxlen=max_samples)
        self._status_counts: Counter[str] = Counter()
        self._total_requests = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0

    def record_request(
        self,
        *,
        status_code: str,
        latency_ms: float,
        ttft_ms: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        with self._lock:
            self._total_requests += 1
            self._status_counts[status_code] += 1
            self._latencies_ms.append(max(0.0, float(latency_ms)))
            if ttft_ms is not None:
                self._ttfts_ms.append(max(0.0, float(ttft_ms)))
            self._total_prompt_tokens += max(0, int(prompt_tokens))
            self._total_completion_tokens += max(0, int(completion_tokens))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            sorted_lat = sorted(self._latencies_ms)
            sorted_ttft = sorted(self._ttfts_ms)
            ok_count = self._status_counts.get("MODEL_READY", 0) + self._status_counts.get("OK", 0)
            error_count = self._total_requests - ok_count
            return {
                "total_requests": self._total_requests,
                "successful_requests": ok_count,
                "error_or_unavailable_requests": error_count,
                "error_rate": round(error_count / max(1, self._total_requests), 4),
                "status_breakdown": dict(self._status_counts),
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_completion_tokens": self._total_completion_tokens,
                "latency_ms_p50": _percentile(sorted_lat, 50.0),
                "latency_ms_p95": _percentile(sorted_lat, 95.0),
                "ttft_ms_p50": _percentile(sorted_ttft, 50.0),
                "ttft_ms_p95": _percentile(sorted_ttft, 95.0),
            }
