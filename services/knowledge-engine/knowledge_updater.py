from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

try:  # dual-import-guard
    from .contradiction_detector import DetectedContradiction, KnowledgeContradictionDetector
except ImportError:
    from contradiction_detector import DetectedContradiction, KnowledgeContradictionDetector
try:  # dual-import-guard
    from .knowledge_graph_builder import EnterpriseKnowledgeGraphBuilder
except ImportError:
    from knowledge_graph_builder import EnterpriseKnowledgeGraphBuilder
try:  # dual-import-guard
    from .relation_extractor import ExtractedRelationTriple
except ImportError:
    from relation_extractor import ExtractedRelationTriple
try:  # dual-import-guard
    from .source_reliability import SourceReliabilityEvaluator
except ImportError:
    from source_reliability import SourceReliabilityEvaluator
try:  # dual-import-guard
    from .temporal_knowledge import BiTemporalKnowledgeStore
except ImportError:
    from temporal_knowledge import BiTemporalKnowledgeStore


@dataclass
class KnowledgeUpdateReceipt:
    version_number: int
    source_id: str
    entities_upserted: int
    triples_added: int
    contradictions_detected: int
    contradictions_resolved: int
    source_trust_score: float
    elapsed_ms: float


class IncrementalKnowledgeUpdater:
    """
    Transactional Knowledge Graph updater with TruthFinder conflict resolution,
    bi-temporal history tracking, and snapshot rollback support.
    """

    def __init__(
        self,
        kg_builder: EnterpriseKnowledgeGraphBuilder,
        temporal_store: BiTemporalKnowledgeStore,
        source_evaluator: SourceReliabilityEvaluator,
        contradiction_detector: KnowledgeContradictionDetector,
    ) -> None:
        self.kg_builder = kg_builder
        self.temporal_store = temporal_store
        self.source_evaluator = source_evaluator
        self.contradiction_detector = contradiction_detector
        self.version_counter: int = 0
        self._snapshots: Dict[int, List[ExtractedRelationTriple]] = {}

    def apply_document_update(
        self,
        tenant_id: str,
        source_id: str,
        document_text: str,
        source_origin_url: str = "",
    ) -> KnowledgeUpdateReceipt:
        start_t = time.perf_counter()
        self.version_counter += 1
        self._snapshots[self.version_counter] = copy.deepcopy(self.kg_builder.triples)

        src_profile = self.source_evaluator.register_or_get_source(
            source_id=source_id, url_or_origin=source_origin_url or source_id
        )
        ingest_stats = self.kg_builder.ingest_document(doc_id=source_id, text=document_text)

        # Scan for contradictions and arbitrate using source trust + confidence
        contradictions: List[DetectedContradiction] = (
            self.contradiction_detector.scan_for_contradictions(self.kg_builder.triples)
        )
        resolved_count = self._arbitrate_contradictions(contradictions)

        # Sync active triples into Bi-Temporal Ledger
        for t in self.kg_builder.triples[-ingest_stats["relations_extracted"] :]:
            self.temporal_store.insert_temporal_quad(
                tenant_id=tenant_id,
                subject_id=t.subject_id,
                subject_name=t.subject_name,
                predicate=t.predicate,
                object_id=t.object_id,
                object_name=t.object_name,
                confidence=t.confidence,
                source_id=source_id,
                close_prior_single_valued=(t.predicate in self.contradiction_detector.FUNCTIONAL_PREDICATES),
            )

        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)
        return KnowledgeUpdateReceipt(
            version_number=self.version_counter,
            source_id=source_id,
            entities_upserted=ingest_stats["entities_extracted"],
            triples_added=ingest_stats["relations_extracted"],
            contradictions_detected=len(contradictions),
            contradictions_resolved=resolved_count,
            source_trust_score=src_profile.bayesian_trust_score,
            elapsed_ms=elapsed_ms,
        )

    def rollback_to_version(self, target_version: int) -> bool:
        if target_version not in self._snapshots:
            return False
        self.kg_builder.triples = copy.deepcopy(self._snapshots[target_version])
        return True

    def _arbitrate_contradictions(self, contradictions: List[DetectedContradiction]) -> int:
        if not contradictions:
            return 0
        triple_map = {t.triple_id: t for t in self.kg_builder.triples}
        loser_ids: set[str] = set()

        for conflict in contradictions:
            ta = triple_map.get(conflict.triple_a_id)
            tb = triple_map.get(conflict.triple_b_id)
            if not ta or not tb:
                continue

            score_a = ta.confidence * self.source_evaluator.register_or_get_source(ta.source_id).bayesian_trust_score
            score_b = tb.confidence * self.source_evaluator.register_or_get_source(tb.source_id).bayesian_trust_score

            if score_a >= score_b:
                loser_ids.add(tb.triple_id)
                self.source_evaluator.record_verification_outcome(ta.source_id, corroborated=True)
                self.source_evaluator.record_verification_outcome(tb.source_id, corroborated=False)
            else:
                loser_ids.add(ta.triple_id)
                self.source_evaluator.record_verification_outcome(tb.source_id, corroborated=True)
                self.source_evaluator.record_verification_outcome(ta.source_id, corroborated=False)

        if loser_ids:
            self.kg_builder.triples = [
                t for t in self.kg_builder.triples if t.triple_id not in loser_ids
            ]
        return len(loser_ids)
