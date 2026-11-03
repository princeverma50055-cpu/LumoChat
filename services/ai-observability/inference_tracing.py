from __future__ import annotations

import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TraceSpan:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    operation_name: str
    service_component: str  # "security_gate", "rag_retriever", "brain_engine", "vllm_worker"
    start_time_ns: int
    end_time_ns: int = 0
    status: str = "OK"  # "OK", "ERROR"
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def duration_ms(self) -> float:
        if self.end_time_ns <= self.start_time_ns:
            return 0.0
        return round((self.end_time_ns - self.start_time_ns) / 1_000_000.0, 3)

    @property
    def w3c_traceparent(self) -> str:
        return f"00-{self.trace_id}-{self.span_id}-01"


@dataclass
class DistributedTraceSummary:
    trace_id: str
    root_operation: str
    total_duration_ms: float
    span_count: int
    bottleneck_span_name: str
    bottleneck_share_pct: float
    has_errors: bool
    waterfall_spans: List[Dict[str, Any]] = field(default_factory=list)


class DistributedInferenceTracer:
    """
    OpenTelemetry-compatible distributed tracer supporting W3C traceparent
    headers, hierarchical span waterfalls, and bottleneck attribution.
    """

    def __init__(self) -> None:
        self._traces: Dict[str, List[TraceSpan]] = {}

    def start_trace(
        self,
        operation_name: str,
        service_component: str = "api_gateway",
        incoming_traceparent: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> TraceSpan:
        parent_id: Optional[str] = None
        if incoming_traceparent:
            parts = incoming_traceparent.strip().split("-")
            if len(parts) == 4 and len(parts[1]) == 32 and len(parts[2]) == 16:
                trace_id = parts[1]
                parent_id = parts[2]
            else:
                trace_id = secrets.token_hex(16)
        else:
            trace_id = secrets.token_hex(16)

        span = TraceSpan(
            trace_id=trace_id,
            span_id=secrets.token_hex(8),
            parent_span_id=parent_id,
            operation_name=operation_name,
            service_component=service_component,
            start_time_ns=time.perf_counter_ns(),
            attributes=attributes or {},
        )
        self._traces.setdefault(trace_id, []).append(span)
        return span

    def start_child_span(
        self,
        parent_span: TraceSpan,
        operation_name: str,
        service_component: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> TraceSpan:
        child = TraceSpan(
            trace_id=parent_span.trace_id,
            span_id=secrets.token_hex(8),
            parent_span_id=parent_span.span_id,
            operation_name=operation_name,
            service_component=service_component,
            start_time_ns=time.perf_counter_ns(),
            attributes=attributes or {},
        )
        self._traces.setdefault(parent_span.trace_id, []).append(child)
        return child

    @staticmethod
    def end_span(
        span: TraceSpan,
        status: str = "OK",
        extra_attributes: Optional[Dict[str, Any]] = None,
    ) -> TraceSpan:
        span.end_time_ns = time.perf_counter_ns()
        span.status = status
        if extra_attributes:
            span.attributes.update(extra_attributes)
        return span

    def analyze_trace(self, trace_id: str) -> DistributedTraceSummary:
        spans = self._traces.get(trace_id, [])
        if not spans:
            raise KeyError(f"Trace '{trace_id}' not found.")

        root = spans[0]
        total_ms = max(root.duration_ms, sum(s.duration_ms for s in spans[1:]), 0.001)

        leaf_spans = [s for s in spans if s.parent_span_id is not None] or [root]
        bottleneck = max(leaf_spans, key=lambda s: s.duration_ms)
        share_pct = round(min(100.0, (bottleneck.duration_ms / total_ms) * 100.0), 2)

        waterfall = [
            {
                "span_id": s.span_id,
                "parent_span_id": s.parent_span_id,
                "operation": s.operation_name,
                "component": s.service_component,
                "duration_ms": s.duration_ms,
                "status": s.status,
                "attributes": s.attributes,
            }
            for s in spans
        ]

        return DistributedTraceSummary(
            trace_id=trace_id,
            root_operation=root.operation_name,
            total_duration_ms=round(total_ms, 3),
            span_count=len(spans),
            bottleneck_span_name=f"{bottleneck.service_component}.{bottleneck.operation_name}",
            bottleneck_share_pct=share_pct,
            has_errors=any(s.status != "OK" for s in spans),
            waterfall_spans=waterfall,
        )
