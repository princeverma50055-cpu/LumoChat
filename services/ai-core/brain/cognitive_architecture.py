from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class CognitivePhase(str, Enum):
    PERCEPTION = "perception"
    CONTEXTUALIZATION = "contextualization"
    PLANNING = "planning"
    DEEP_REASONING = "deep_reasoning"
    LOGICAL_VALIDATION = "logical_validation"
    DECISION_SYNTHESIS = "decision_synthesis"
    SELF_REFLECTION = "self_reflection"
    VERIFICATION = "verification"
    COMPLETED = "completed"


class ProcessingMode(str, Enum):
    SYSTEM_1_FAST = "system_1_fast"          # Low-latency direct heuristic path
    SYSTEM_2_ANALYTICAL = "system_2_analytical"  # Multi-step CoT + Verification
    SYSTEM_2_DEEP_TOT = "system_2_deep_tot"      # Tree-of-Thoughts + MCTS + Reflexion


@dataclass
class MemorySlot:
    slot_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source: str = "context"  # e.g., "rag", "episodic", "user_input", "tool_output"
    content: str = ""
    salience: float = 0.8
    relevance: float = 0.8
    created_at_ts: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def compute_activation(self, current_ts: Optional[float] = None, decay_rate: float = 0.015) -> float:
        """Computes ACT-R style memory activation with temporal exponential decay."""
        now = current_ts if current_ts is not None else time.time()
        age_seconds = max(0.0, now - self.created_at_ts)
        temporal_factor = math.exp(-decay_rate * age_seconds)
        return round(self.salience * 0.55 + self.relevance * 0.45 * temporal_factor, 4)


@dataclass
class CognitiveTraceEvent:
    phase: CognitivePhase
    module: str
    summary: str
    latency_ms: float
    confidence_delta: float = 0.0
    artifacts: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class GlobalWorkspaceState:
    """Central blackboard state shared across all LUMO Brain cognitive modules."""
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: Optional[str] = None
    user_id: Optional[str] = None
    raw_query: str = ""
    normalized_intent: str = ""
    domain: str = "general"
    complexity_score: float = 0.5
    processing_mode: ProcessingMode = ProcessingMode.SYSTEM_2_ANALYTICAL
    current_phase: CognitivePhase = CognitivePhase.PERCEPTION

    # Memory buffers
    working_memory: List[MemorySlot] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)

    # Intermediate reasoning & planning artifacts
    execution_plan: Dict[str, Any] = field(default_factory=dict)
    reasoning_chains: List[Dict[str, Any]] = field(default_factory=list)
    logical_proofs: List[Dict[str, Any]] = field(default_factory=list)
    candidate_solutions: List[Dict[str, Any]] = field(default_factory=list)
    selected_decision: Dict[str, Any] = field(default_factory=dict)

    # Drafts, Critique & Verification
    draft_response: str = ""
    final_response: str = ""
    reflection_critiques: List[Dict[str, Any]] = field(default_factory=list)
    verification_report: Dict[str, Any] = field(default_factory=dict)
    confidence_report: Dict[str, Any] = field(default_factory=dict)
    uncertainty_report: Dict[str, Any] = field(default_factory=dict)

    # Telemetry
    traces: List[CognitiveTraceEvent] = field(default_factory=list)
    max_Working_memory_slots: int = 16

    def add_memory_slot(
        self,
        content: str,
        source: str,
        salience: float = 0.75,
        relevance: float = 0.80,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemorySlot:
        slot = MemorySlot(
            source=source,
            content=content.strip(),
            salience=max(0.0, min(1.0, salience)),
            relevance=max(0.0, min(1.0, relevance)),
            metadata=metadata or {},
        )
        self.working_memory.append(slot)
        self.prune_working_memory()
        return slot

    def prune_working_memory(self) -> None:
        """Retains top-K active slots according to ACT-R activation score."""
        now = time.time()
        self.working_memory.sort(key=lambda s: s.compute_activation(now), reverse=True)
        if len(self.working_memory) > self.max_Working_memory_slots:
            self.working_memory = self.working_memory[: self.max_Working_memory_slots]

    def get_active_context_block(self, top_k: int = 8) -> str:
        self.prune_working_memory()
        selected = self.working_memory[:top_k]
        if not selected:
            return "No auxiliary working memory context."
        return "\n".join(
            f"[{ idx + 1 } | {s.source.upper()} | act={s.compute_activation():.2f}] {s.content}"
            for idx, s in enumerate(selected)
        )

    def record_trace(
        self,
        phase: CognitivePhase,
        module: str,
        summary: str,
        latency_ms: float,
        confidence_delta: float = 0.0,
        artifacts: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.current_phase = phase
        self.traces.append(
            CognitiveTraceEvent(
                phase=phase,
                module=module,
                summary=summary,
                latency_ms=round(latency_ms, 2),
                confidence_delta=round(confidence_delta, 4),
                artifacts=artifacts or {},
            )
        )


class CognitiveArchitectureManager:
    """Determines cognitive routing mode (System-1 vs System-2) and initializes workspace state."""

    COMPLEX_KEYWORDS = {
        "architect", "prove", "optimize", "debug", "security", "concurrency",
        "distributed", "algorithm", "mathematical", "tradeoff", "compare",
        "design", "production", "theorem", "async", "deadlock", "migrations",
    }

    def initialize_workspace(
        self,
        query: str,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        rag_Snippets: Optional[List[str]] = None,
        memory_snippets: Optional[List[str]] = None,
    ) -> GlobalWorkspaceState:
        start_t = time.perf_counter()
        complexity = self.estimate_query_complexity(query)
        domain = self.detect_domain(query)

        if complexity < 0.32:
            mode = ProcessingMode.SYSTEM_1_FAST
        elif complexity < 0.68:
            mode = ProcessingMode.SYSTEM_2_ANALYTICAL
        else:
            mode = ProcessingMode.SYSTEM_2_DEEP_TOT

        state = GlobalWorkspaceState(
            tenant_id=tenant_id,
            user_id=user_id,
            raw_query=query.strip(),
            normalized_intent=self._extract_core_intent(query),
            domain=domain,
            complexity_score=complexity,
            processing_mode=mode,
        )

        state.add_memory_slot(content=query, source="user_query", salience=1.0, relevance=1.0)

        for snip in (rag_Snippets or []):
            if snip.strip():
                state.add_memory_slot(content=snip, source="rag_library", salience=0.88, relevance=0.90)

        for mem in (memory_snippets or []):
            if mem.strip():
                state.add_memory_slot(content=mem, source="long_term_memory", salience=0.82, relevance=0.85)

        elapsed_ms = (time.perf_counter() - start_t) * 1000
        state.record_trace(
            phase=CognitivePhase.PERCEPTION,
            module="CognitiveArchitectureManager",
            summary=f"Initialized workspace in {mode.value} mode (complexity={complexity:.2f}, domain={domain})",
            latency_ms=elapsed_ms,
            artifacts={"complexity": complexity, "domain": domain, "mode": mode.value},
        )
        return state

    @classmethod
    def estimate_query_complexity(cls, query: str) -> float:
        words = query.lower().split()
        word_count = len(words)
        length_factor = min(0.45, word_count / 120.0)

        kw_hits = sum(1 for w in words if w.strip(".,?!():;") in cls.COMPLEX_KEYWORDS)
        kw_factor = min(0.35, kw_hits * 0.08)

        structural_factor = 0.0
        if "```" in query or "def " in query or "class " in query or "SELECT " in query:
            structural_factor += 0.15
        if query.count("?") > 1 or "\n" in query:
            structural_factor += 0.10

        return round(min(1.0, max(0.1, length_factor + kw_factor + structural_factor)), 4)

    @staticmethod
    def detect_domain(query: str) -> str:
        q = query.lower()
        if any(k in q for k in ("python", "fastapi", "nextjs", "react", "docker", "sql", "code", "bug", "api")):
            return "software_engineering"
        if any(k in q for k in ("equation", "integral", "matrix", "probability", "theorem", "proof", "calculate")):
            return "mathematics_logic"
        if any(k in q for k in ("architecture", "system", "scale", "latency", "database", "kubernetes", "vllm")):
            return "systems_architecture"
        if any(k in q for k in ("billing", "razorpay", "revenue", "pricing", "subscription", "strategy")):
            return "business_operations"
        return "general_analytical"

    @staticmethod
    def _extract_core_intent(query: str) -> str:
        cleaned = " ".join(query.strip().split())
        return cleaned[:280] if len(cleaned) > 280 else cleaned
