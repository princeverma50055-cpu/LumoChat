from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:  # dual-import-guard
    from .cognitive_architecture import CognitivePhase, GlobalWorkspaceState
except ImportError:
    from cognitive_architecture import CognitivePhase, GlobalWorkspaceState


@dataclass
class ContextualGroundingResult:
    resolved_query: str
    explicit_constraints: List[str]
    implicit_assumptions: List[str]
    temporal_anchor: str
    entity_bindings: Dict[str, str] = field(default_factory=dict)
    context_alignment_score: float = 0.85


class ContextualReasoner:
    """Resolves ambiguity, extracts hard/soft constraints, and grounds queries in workspace memory."""

    CONSTRAINT_PATTERNS = [
        re.compile(r"\b(?:must|should|only|strictly|without|never|avoid|require|ensure|limit to)\s+([^.,;\n]{3,90})", re.IGNORECASE),
        re.compile(r"\b(?:in|using|compatible with)\s+(python|typescript|nextjs|fastapi|postgresql|docker|rust|go)\b", re.IGNORECASE),
    ]
    PRONOUN_PATTERN = re.compile(r"\b(it|this|that|they|those|the above|previous)\b", re.IGNORECASE)

    def ground_context(
        self,
        state: GlobalWorkspaceState,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> ContextualGroundingResult:
        start_t = time.perf_counter()
        history = conversation_history or []

        resolved_query, bindings = self._resolve_coreferences(state.raw_query, history)
        constraints = self._extract_constraints(resolved_query)
        assumptions = self._infer_domain_assumptions(state.domain, resolved_query)
        alignment_score = self._score_context_alignment(resolved_query, state)

        state.constraints.extend(c for c in constraints if c not in state.constraints)
        state.assumptions.extend(a for a in assumptions if a not in state.assumptions)
        state.normalized_intent = resolved_query

        result = ContextualGroundingResult(
            resolved_query=resolved_query,
            explicit_constraints=state.constraints,
            implicit_assumptions=state.assumptions,
            temporal_anchor="2026-production-baseline",
            entity_bindings=bindings,
            context_alignment_score=alignment_score,
        )

        elapsed_ms = (time.perf_counter() - start_t) * 1000
        state.record_trace(
            phase=CognitivePhase.CONTEXTUALIZATION,
            module="ContextualReasoner",
            summary=f"Extracted {len(constraints)} constraints, {len(assumptions)} assumptions (alignment={alignment_score:.2f})",
            latency_ms=elapsed_ms,
            artifacts={
                "constraints": state.constraints,
                "assumptions": state.assumptions,
                "entity_bindings": bindings,
                "alignment_score": alignment_score,
            },
        )
        return result

    def _resolve_coreferences(
        self, query: str, history: List[Dict[str, str]]
    ) -> tuple[str, Dict[str, str]]:
        bindings: Dict[str, str] = {}
        if not history or not self.PRONOUN_PATTERN.search(query):
            return query, bindings

        # Find the most recent salient noun phrase or technical subject from prior turns
        recent_subjects: List[str] = []
        for turn in reversed(history[-4:]):
            content = turn.get("content", "")
            matches = re.findall(r"\b([A-Z][A-Za-z0-9_\-\.]{2,30}|[a-z]+_[a-z0-9_]+)\b", content)
            for m in matches:
                if m.lower() not in {"the", "this", "that", "what", "when", "where", "how", "please"}:
                    recent_subjects.append(m)
            if recent_subjects:
                break

        if recent_subjects:
            primary_entity = recent_subjects[0]
            bindings["primary_referent"] = primary_entity
            resolved = f"{query.strip()} [Context Referent: {primary_entity}]"
            return resolved, bindings

        return query, bindings

    def _extract_constraints(self, query: str) -> List[str]:
        found: List[str] = []
        for pattern in self.CONSTRAINT_PATTERNS:
            for match in pattern.finditer(query):
                clause = match.group(0).strip()
                if clause and clause not in found:
                    found.append(clause)
        return found

    @staticmethod
    def _infer_domain_assumptions(domain: str, query: str) -> List[str]:
        assumptions: List[str] = []
        if domain == "software_engineering":
            assumptions.append("Code must be production-safe, type-annotated, and free of placeholder stubs.")
            if "async" in query.lower() or "fastapi" in query.lower():
                assumptions.append("Non-blocking async/await I/O patterns are required.")
        elif domain == "mathematics_logic":
            assumptions.append("All intermediate algebraic steps and boundary conditions must be verified.")
        elif domain == "systems_architecture":
            assumptions.append("High availability, tenant isolation, and horizontal scalability apply.")
        else:
            assumptions.append("Responses must be factually grounded in available workspace context.")
        return assumptions

    @staticmethod
    def _score_context_alignment(query: str, state: GlobalWorkspaceState) -> float:
        query_tokens = {w.lower().strip(".,?!():;") for w in query.split() if len(w) > 2}
        if not query_tokens or not state.working_memory:
            return 0.75

        overlap_scores: List[float] = []
        for slot in state.working_memory:
            slot_tokens = {w.lower().strip(".,?!():;") for w in slot.content.split() if len(w) > 2}
            if not slot_tokens:
                continue
            overlap = len(query_tokens & slot_tokens) / float(len(query_tokens))
            overlap_scores.append(min(1.0, overlap * 1.5))

        if not overlap_scores:
            return 0.75
        return round(min(1.0, max(0.5, sum(overlap_scores) / len(overlap_scores))), 4)
