from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Set, Tuple

try:  # dual-import-guard
    from .relation_extractor import ExtractedRelationTriple
except ImportError:
    from relation_extractor import ExtractedRelationTriple


@dataclass
class DetectedContradiction:
    contradiction_type: str  # "polarity_negation", "functional_cardinality", "asymmetric_cycle", "numeric_discrepancy"
    severity: float          # 0.0 to 1.0
    triple_a_id: str
    triple_b_id: str
    explanation: str
    recommended_action: str


class KnowledgeContradictionDetector:
    """
    Symbolic and numerical contradiction detector over knowledge triples.
    """

    FUNCTIONAL_PREDICATES: Set[str] = {
        "has_primary_database",
        "owned_by",
        "has_headquarters",
        "has_license",
        "priced_at",
    }

    ASYMMETRIC_PREDICATES: Set[str] = {
        "outperforms",
        "is_parent_of",
        "succeeded_by",
    }

    def scan_for_contradictions(
        self, triples: List[ExtractedRelationTriple]
    ) -> List[DetectedContradiction]:
        conflicts: List[DetectedContradiction] = []
        n = len(triples)

        for i in range(n):
            for j in range(i + 1, n):
                t1 = triples[i]
                t2 = triples[j]

                # 1. Direct Polarity Negation Conflict: Same (S, P, O) with opposite is_negated
                if (
                    t1.subject_id == t2.subject_id
                    and t1.predicate == t2.predicate
                    and t1.object_id == t2.object_id
                    and t1.is_negated != t2.is_negated
                ):
                    conflicts.append(
                        DetectedContradiction(
                            contradiction_type="polarity_negation",
                            severity=0.95,
                            triple_a_id=t1.triple_id,
                            triple_b_id=t2.triple_id,
                            explanation=(
                                f"Direct negation conflict on ({t1.subject_name}, {t1.predicate}, "
                                f"{t1.object_name}): affirmative vs negated claim."
                            ),
                            recommended_action="Resolve via SourceReliabilityEvaluator TruthFinder score.",
                        )
                    )
                    continue

                # 2. Functional Cardinality Conflict OR Numeric Discrepancy on same (S, P)
                if (
                    t1.subject_id == t2.subject_id
                    and t1.predicate == t2.predicate
                    and not t1.is_negated
                    and not t2.is_negated
                    and t1.object_id != t2.object_id
                ):
                    num_conflict = self._check_numeric_discrepancy(t1, t2)
                    if num_conflict is not None:
                        conflicts.append(num_conflict)
                    elif t1.predicate in self.FUNCTIONAL_PREDICATES:
                        conflicts.append(
                            DetectedContradiction(
                                contradiction_type="functional_cardinality",
                                severity=0.82,
                                triple_a_id=t1.triple_id,
                                triple_b_id=t2.triple_id,
                                explanation=(
                                    f"Functional predicate '{t1.predicate}' for '{t1.subject_name}' "
                                    f"has conflicting objects: '{t1.object_name}' vs '{t2.object_name}'."
                                ),
                                recommended_action="Apply bi-temporal supersede or source trust arbitration.",
                            )
                        )

                # 3. Asymmetric Cycle Conflict: (A, P, B) and (B, P, A)
                if (
                    t1.predicate == t2.predicate
                    and t1.predicate in self.ASYMMETRIC_PREDICATES
                    and not t1.is_negated
                    and not t2.is_negated
                    and t1.subject_id == t2.object_id
                    and t1.object_id == t2.subject_id
                ):
                    conflicts.append(
                        DetectedContradiction(
                            contradiction_type="asymmetric_cycle",
                            severity=0.88,
                            triple_a_id=t1.triple_id,
                            triple_b_id=t2.triple_id,
                            explanation=(
                                f"Asymmetric relation cycle detected: '{t1.subject_name}' {t1.predicate} "
                                f"'{t1.object_name}' AND vice-versa."
                            ),
                            recommended_action="Retain higher-confidence directional edge and prune cycle.",
                        )
                    )

        return conflicts

    @staticmethod
    def _check_numeric_discrepancy(
        t1: ExtractedRelationTriple, t2: ExtractedRelationTriple
    ) -> DetectedContradiction | None:
        m1 = re.search(r"(\d+(?:\.\d+)?)", t1.object_name)
        m2 = re.search(r"(\d+(?:\.\d+)?)", t2.object_name)
        if not m1 or not m2:
            return None

        v1 = float(m1.group(1))
        v2 = float(m2.group(1))
        denom = max(abs(v1), abs(v2), 1e-6)
        rel_diff = abs(v1 - v2) / denom

        if rel_diff > 0.20:
            return DetectedContradiction(
                contradiction_type="numeric_discrepancy",
                severity=round(min(0.95, 0.50 + rel_diff * 0.5), 4),
                triple_a_id=t1.triple_id,
                triple_b_id=t2.triple_id,
                explanation=(
                    f"Numeric discrepancy ({rel_diff*100:.1f}% difference) for "
                    f"({t1.subject_name}, {t1.predicate}): '{t1.object_name}' vs '{t2.object_name}'."
                ),
                recommended_action="Prefer most recent primary/official source metric.",
            )
        return None
