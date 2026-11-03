from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class BiTemporalQuad:
    quad_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = "global"
    subject_id: str = ""
    subject_name: str = ""
    predicate: str = ""
    object_id: str = ""
    object_name: str = ""
    valid_from: float = field(default_factory=time.time)
    valid_to: Optional[float] = None  # None = currently valid in real world
    tx_from: float = field(default_factory=time.time)
    tx_to: Optional[float] = None     # None = currently active in DB ledger
    confidence: float = 0.90
    source_id: str = "default"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_valid_at(self, valid_ts: float, tx_ts: Optional[float] = None) -> bool:
        check_tx = tx_ts if tx_ts is not None else time.time()
        valid_match = (self.valid_from <= valid_ts) and (
            self.valid_to is None or valid_ts < self.valid_to
        )
        tx_match = (self.tx_from <= check_tx) and (
            self.tx_to is None or check_tx < self.tx_to
        )
        return valid_match and tx_match


class BiTemporalKnowledgeStore:
    """
    Bi-Temporal Knowledge Ledger supporting AS-OF time-travel queries,
    non-destructive temporal closing of superseded facts, and Allen's Interval Algebra.
    """

    def __init__(self) -> None:
        self._quads: Dict[str, BiTemporalQuad] = {}

    def insert_temporal_quad(
        self,
        tenant_id: str,
        subject_id: str,
        subject_name: str,
        predicate: str,
        object_id: str,
        object_name: str,
        valid_from: Optional[float] = None,
        valid_to: Optional[float] = None,
        confidence: float = 0.90,
        source_id: str = "default",
        close_prior_single_valued: bool = False,
    ) -> BiTemporalQuad:
        now = time.time()
        v_from = valid_from if valid_from is not None else now

        if close_prior_single_valued:
            for existing in self._quads.values():
                if (
                    existing.tenant_id == tenant_id
                    and existing.subject_id == subject_id
                    and existing.predicate == predicate
                    and existing.tx_to is None
                    and existing.valid_to is None
                    and existing.object_id != object_id
                ):
                    existing.valid_to = v_from
                    existing.tx_to = now

        quad = BiTemporalQuad(
            tenant_id=tenant_id,
            subject_id=subject_id,
            subject_name=subject_name,
            predicate=predicate,
            object_id=object_id,
            object_name=object_name,
            valid_from=v_from,
            valid_to=valid_to,
            tx_from=now,
            tx_to=None,
            confidence=confidence,
            source_id=source_id,
        )
        self._quads[quad.quad_id] = quad
        return quad

    def query_as_of(
        self,
        tenant_id: str,
        valid_at_ts: Optional[float] = None,
        tx_at_ts: Optional[float] = None,
        subject_id: Optional[str] = None,
        predicate: Optional[str] = None,
    ) -> List[BiTemporalQuad]:
        now = time.time()
        v_ts = valid_at_ts if valid_at_ts is not None else now
        t_ts = tx_at_ts if tx_at_ts is not None else now

        matches: List[BiTemporalQuad] = []
        for quad in self._quads.values():
            if quad.tenant_id != tenant_id:
                continue
            if subject_id and quad.subject_id != subject_id:
                continue
            if predicate and quad.predicate != predicate:
                continue
            if quad.is_valid_at(valid_ts=v_ts, tx_ts=t_ts):
                matches.append(quad)

        return matches

    @staticmethod
    def intervals_overlap(
        start_a: float,
        end_a: Optional[float],
        start_b: float,
        end_b: Optional[float],
    ) -> bool:
        """Allen's Interval Algebra overlap test where None represents +infinity."""
        eff_end_a = float("inf") if end_a is None else end_a
        eff_end_b = float("inf") if end_b is None else end_b
        return max(start_a, start_b) < min(eff_end_a, eff_end_b)
