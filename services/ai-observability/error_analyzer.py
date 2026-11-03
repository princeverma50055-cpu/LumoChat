from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class ErrorClusterAggregate:
    fingerprint: str
    taxonomy_category: str
    canonical_message: str
    occurrence_count: int
    affected_components: List[str] = field(default_factory=list)
    recommended_remediation: str = ""
    first_seen_ts: float = field(default_factory=time.time)
    last_seen_ts: float = field(default_factory=time.time)


class ErrorRootCauseAnalyzer:
    """
    Normalizes dynamic IDs/hex addresses in stack traces, groups recurring errors
    by SHA-256 fingerprint, and maps failures to automated remediation playbooks.
    """

    DYNAMIC_TOKEN_STRIP_RE = re.compile(
        r"(?:0x[0-9a-fA-F]+|\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b|\b\d{2,}\b)"
    )

    TAXONOMY_RULES: List[tuple[str, re.Pattern[str], str]] = [
        (
            "cuda_oom",
            re.compile(r"(?:CUDA out of memory|OutOfMemoryError|physical KV cache blocks)", re.IGNORECASE),
            "Trigger GPUMemoryManager watermark preemption or route to quantized AWQ-INT4 model.",
        ),
        (
            "upstream_timeout",
            re.compile(r"(?:TimeoutError|timed out|DeadlineExceeded)", re.IGNORECASE),
            "Open endpoint circuit breaker and failover to secondary Ollama/vLLM worker.",
        ),
        (
            "database_connection",
            re.compile(r"(?:PostgresError|ConnectionDoesNotExistError|asyncpg|pool exhausted)", re.IGNORECASE),
            "Recycle SQLAlchemy AsyncEngine connection pool and verify pgvector container health.",
        ),
        (
            "rate_limit_429",
            re.compile(r"(?:429|Rate limit exceeded|quota exhausted)", re.IGNORECASE),
            "Apply client Retry-After header backoff or upgrade tenant subscription tier.",
        ),
    ]

    def __init__(self) -> None:
        self._clusters: Dict[str, ErrorClusterAggregate] = {}

    def ingest_exception(
        self, component: str, error_message: str, stack_trace: str = ""
    ) -> ErrorClusterAggregate:
        normalized = self.DYNAMIC_TOKEN_STRIP_RE.sub("<NUM>", f"{error_message} {stack_trace}").strip()
        fp = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

        category, remediation = self._classify_taxonomy(error_message)
        now = time.time()

        if fp in self._clusters:
            cluster = self._clusters[fp]
            cluster.occurrence_count += 1
            cluster.last_seen_ts = now
            if component not in cluster.affected_components:
                cluster.affected_components.append(component)
            return cluster

        cluster = ErrorClusterAggregate(
            fingerprint=fp,
            taxonomy_category=category,
            canonical_message=error_message[:200],
            occurrence_count=1,
            affected_components=[component],
            recommended_remediation=remediation,
            first_seen_ts=now,
            last_seen_ts=now,
        )
        self._clusters[fp] = cluster
        return cluster

    def list_top_error_clusters(self, top_k: int = 5) -> List[ErrorClusterAggregate]:
        return sorted(
            self._clusters.values(), key=lambda c: c.occurrence_count, reverse=True
        )[:top_k]

    def _classify_taxonomy(self, msg: str) -> tuple[str, str]:
        for cat, pat, playbook in self.TAXONOMY_RULES:
            if pat.search(msg):
                return cat, playbook
        return "application_runtime_error", "Inspect distributed trace waterfall and FastAPI structured logs."
