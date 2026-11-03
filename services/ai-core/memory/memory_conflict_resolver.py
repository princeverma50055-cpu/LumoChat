from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

try:  # dual-import-guard
    from .semantic_memory import SemanticFactRecord, SemanticMemoryStore
except ImportError:
    from semantic_memory import SemanticFactRecord, SemanticMemoryStore


@dataclass
class ConflictResolutionEvent:
    resolution_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = ""
    user_id: str = ""
    subject: str = ""
    predicate: str = ""
    old_fact_id: str = ""
    old_value: str = ""
    new_fact_id: str = ""
    new_value: str = ""
    strategy_applied: str = ""  # "temporal_supersede", "confidence_override", "coexist_multi_valued"
    resolved_at_ts: float = field(default_factory=time.time)


class MemoryConflictResolver:
    """
    Detects and resolves semantic contradictions when new user statements conflict
    with previously stored facts.
    """

    # Functional predicates can only hold one active value per subject at a time
    SINGLE_VALUED_PREDICATES: Set[str] = {
        "has_name",
        "owns_project",
        "lives_in",
        "current_role",
        "primary_database",
        "prefers_theme",
    }

    EXCLUSIVE_VALUE_GROUPS: List[Set[str]] = [
        {"dark mode", "light mode"},
        {"postgresql", "mysql", "mongodb", "sqlite"},
        {"npm", "pnpm", "yarn", "bun"},
    ]

    def __init__(self) -> None:
        self.resolution_history: List[ConflictResolutionEvent] = []

    def reconcile_fact(
        self,
        store: SemanticMemoryStore,
        candidate_fact: SemanticFactRecord,
    ) -> List[ConflictResolutionEvent]:
        events: List[ConflictResolutionEvent] = []
        active_facts = store.get_active_facts(candidate_fact.tenant_id, candidate_fact.user_id)

        for existing in active_facts:
            if existing.fact_id == candidate_fact.fact_id:
                continue
            if existing.subject.lower() != candidate_fact.subject.lower():
                continue
            if existing.predicate != candidate_fact.predicate:
                continue
            if existing.object_value.strip().lower() == candidate_fact.object_value.strip().lower():
                continue

            is_conflict = (
                candidate_fact.predicate in self.SINGLE_VALUED_PREDICATES
                or self._are_values_mutually_exclusive(existing.object_value, candidate_fact.object_value)
            )

            if is_conflict:
                # Apply recency + confidence superiority rule
                recency_advantage = (
                    candidate_fact.lifecycle.created_at_ts >= existing.lifecycle.created_at_ts
                )
                if recency_advantage and candidate_fact.confidence >= (existing.confidence - 0.15):
                    existing.superseded_by = candidate_fact.fact_id
                    strategy = "temporal_supersede"
                elif candidate_fact.confidence > existing.confidence:
                    existing.superseded_by = candidate_fact.fact_id
                    strategy = "confidence_override"
                else:
                    candidate_fact.superseded_by = existing.fact_id
                    strategy = "retained_higher_confidence_prior"

                evt = ConflictResolutionEvent(
                    tenant_id=candidate_fact.tenant_id,
                    user_id=candidate_fact.user_id,
                    subject=candidate_fact.subject,
                    predicate=candidate_fact.predicate,
                    old_fact_id=existing.fact_id,
                    old_value=existing.object_value,
                    new_fact_id=candidate_fact.fact_id,
                    new_value=candidate_fact.object_value,
                    strategy_applied=strategy,
                )
                self.resolution_history.append(evt)
                events.append(evt)

        return events

    def _are_values_mutually_exclusive(self, val_a: str, val_b: str) -> bool:
        a_low = val_a.strip().lower()
        b_low = val_b.strip().lower()
        for group in self.EXCLUSIVE_VALUE_GROUPS:
            a_hits = {item for item in group if item in a_low}
            b_hits = {item for item in group if item in b_low}
            if a_hits and b_hits and a_hits != b_hits:
                return True
        return False
