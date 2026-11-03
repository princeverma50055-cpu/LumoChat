from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

try:  # dual-import-guard
    from .contradiction_detector import KnowledgeContradictionDetector
except ImportError:
    from contradiction_detector import KnowledgeContradictionDetector
try:  # dual-import-guard
    from .relation_extractor import ExtractedRelationTriple, RelationExtractor
except ImportError:
    from relation_extractor import ExtractedRelationTriple, RelationExtractor
try:  # dual-import-guard
    from .source_reliability import SourceReliabilityEvaluator
except ImportError:
    from source_reliability import SourceReliabilityEvaluator


@dataclass
class FactVerificationVerdict:
    claim_text: str
    status: str  # "SUPPORTED", "REFUTED", "CONTESTED", "INSUFFICIENT_EVIDENCE"
    truth_probability: float
    corroborating_sources: List[str] = field(default_factory=list)
    contradicting_sources: List[str] = field(default_factory=list)
    supporting_triples: List[str] = field(default_factory=list)
    explanation: str = ""


class FactVerificationEngine:
    """
    Verifies natural-language or structured claims against stored knowledge triples
    and weighted source reliability posteriors.
    """

    def __init__(
        self,
        source_evaluator: SourceReliabilityEvaluator,
        relation_extractor: Optional[RelationExtractor] = None,
        contradiction_detector: Optional[KnowledgeContradictionDetector] = None,
    ) -> None:
        self.source_evaluator = source_evaluator
        self.relation_extractor = relation_extractor or RelationExtractor()
        self.contradiction_detector = contradiction_detector or KnowledgeContradictionDetector()

    def verify_claim(
        self,
        claim_text: str,
        knowledge_base_triples: List[ExtractedRelationTriple],
    ) -> FactVerificationVerdict:
        claim_triples = self.relation_extractor.extract_relations(claim_text, source_id="query_claim")
        if not claim_triples:
            return FactVerificationVerdict(
                claim_text=claim_text,
                status="INSUFFICIENT_EVIDENCE",
                truth_probability=0.50,
                explanation="No structured relational proposition could be parsed from claim.",
            )

        target = claim_triples[0]
        supporting_sources: List[str] = []
        contradicting_sources: List[str] = []
        matched_statements: List[str] = []

        for kb_t in knowledge_base_triples:
            same_subject = (
                kb_t.subject_id == target.subject_id
                or kb_t.subject_name.lower() == target.subject_name.lower()
            )
            same_pred = kb_t.predicate == target.predicate
            if not (same_subject and same_pred):
                continue

            same_object = (
                kb_t.object_id == target.object_id
                or kb_t.object_name.lower() == target.object_name.lower()
            )

            if same_object and kb_t.is_negated == target.is_negated:
                supporting_sources.append(kb_t.source_id)
                matched_statements.append(
                    f"({kb_t.subject_name}, {kb_t.predicate}, {kb_t.object_name}) [src={kb_t.source_id}]"
                )
            elif same_object and kb_t.is_negated != target.is_negated:
                contradicting_sources.append(kb_t.source_id)
            elif not same_object and target.predicate in {"has_primary_database", "founded_by", "owned_by"}:
                contradicting_sources.append(kb_t.source_id)

        if not supporting_sources and not contradicting_sources:
            return FactVerificationVerdict(
                claim_text=claim_text,
                status="INSUFFICIENT_EVIDENCE",
                truth_probability=0.50,
                explanation=f"No matching evidence in Knowledge Base for ({target.subject_name}, {target.predicate}, {target.object_name}).",
            )

        prob = self.source_evaluator.compute_truthfinder_claim_probability(
            supporting_source_ids=supporting_sources,
            contradicting_source_ids=contradicting_sources,
        )

        if prob >= 0.65 and not contradicting_sources:
            status = "SUPPORTED"
        elif prob >= 0.65 and contradicting_sources:
            status = "CONTESTED"
        elif prob <= 0.35:
            status = "REFUTED"
        else:
            status = "CONTESTED"

        return FactVerificationVerdict(
            claim_text=claim_text,
            status=status,
            truth_probability=prob,
            corroborating_sources=supporting_sources,
            contradicting_sources=contradicting_sources,
            supporting_triples=matched_statements,
            explanation=(
                f"Verdict={status} (P={prob:.2f}) backed by {len(supporting_sources)} supporting "
                f"and {len(contradicting_sources)} contradicting source(s)."
            ),
        )
