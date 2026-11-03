from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:  # dual-import-guard
    from .entity_extractor import ExtractedEntity, TypedEntityExtractor
except ImportError:
    from entity_extractor import ExtractedEntity, TypedEntityExtractor


@dataclass
class ExtractedRelationTriple:
    triple_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    subject_id: str = ""
    subject_name: str = ""
    predicate: str = ""
    object_id: str = ""
    object_name: str = ""
    is_negated: bool = False
    confidence: float = 0.85
    evidence_sentence: str = ""
    source_id: str = "default"


class RelationExtractor:
    """
    Extracts canonical <Subject, Predicate, Object> triples between recognized entities,
    detecting negation modifiers ('not', 'never', 'without') and normalizing predicates.
    """

    PREDICATE_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
        ("uses_technology", re.compile(r"\b(?:uses?|built with|powered by|developed in|runs on|integrates?)\b", re.IGNORECASE)),
        ("deployed_on", re.compile(r"\b(?:deployed on|hosted on|hosted by|running on)\b", re.IGNORECASE)),
        ("founded_by", re.compile(r"\b(?:founded by|created by|owned by|developed by|authored by)\b", re.IGNORECASE)),
        ("depends_on", re.compile(r"\b(?:depends on|requires|backed by|connects to)\b", re.IGNORECASE)),
        ("outperforms", re.compile(r"\b(?:outperforms|faster than|beats|exceeds)\b", re.IGNORECASE)),
        ("is_a", re.compile(r"\b(?:is a|is an|acts as a|serves as)\b", re.IGNORECASE)),
        ("has_metric", re.compile(r"\b(?:achieves|reaches|has latency of|scored|costs|priced at)\b", re.IGNORECASE)),
    ]

    NEGATION_CUE_RE = re.compile(r"\b(?:not|never|no|without|neither|nor|cannot|doesn't|don't|isn't)\b", re.IGNORECASE)

    def __init__(self, entity_extractor: Optional[TypedEntityExtractor] = None) -> None:
        self.entity_extractor = entity_extractor or TypedEntityExtractor()

    def extract_relations(
        self,
        text: str,
        source_id: str = "default",
        pre_extracted_entities: Optional[List[ExtractedEntity]] = None,
    ) -> List[ExtractedRelationTriple]:
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", text)
            if len(s.strip()) >= 8
        ]
        all_entities = pre_extracted_entities or self.entity_extractor.extract_entities(text)
        triples: List[ExtractedRelationTriple] = []
        seen_signatures: set[Tuple[str, str, str, bool]] = set()

        for sent in sentences:
            sent_entities = self._find_entities_in_sentence(sent, all_entities)
            if len(sent_entities) < 2:
                continue

            for i in range(len(sent_entities)):
                for j in range(i + 1, len(sent_entities)):
                    subj_ent, subj_pos = sent_entities[i]
                    obj_ent, obj_pos = sent_entities[j]
                    if subj_ent.entity_id == obj_ent.entity_id:
                        continue

                    between_text = sent[subj_pos[1] : obj_pos[0]].strip()
                    if not between_text or len(between_text) > 120:
                        continue

                    predicate, base_conf = self._match_predicate(between_text)
                    if predicate is None:
                        continue

                    is_negated = bool(self.NEGATION_CUE_RE.search(between_text))
                    sig = (subj_ent.entity_id, predicate, obj_ent.entity_id, is_negated)
                    if sig in seen_signatures:
                        continue
                    seen_signatures.add(sig)

                    distance_penalty = min(0.15, (len(between_text) / 120.0) * 0.15)
                    conf = round(max(0.50, base_conf - distance_penalty), 4)

                    triples.append(
                        ExtractedRelationTriple(
                            subject_id=subj_ent.entity_id,
                            subject_name=subj_ent.canonical_name,
                            predicate=predicate,
                            object_id=obj_ent.entity_id,
                            object_name=obj_ent.canonical_name,
                            is_negated=is_negated,
                            confidence=conf,
                            evidence_sentence=sent,
                            source_id=source_id,
                        )
                    )

        return triples

    @staticmethod
    def _find_entities_in_sentence(
        sentence: str, entities: List[ExtractedEntity]
    ) -> List[Tuple[ExtractedEntity, Tuple[int, int]]]:
        hits: List[Tuple[ExtractedEntity, Tuple[int, int]]] = []
        sent_low = sentence.lower()
        for ent in entities:
            for form in [ent.canonical_name] + ent.surface_forms:
                idx = sent_low.find(form.lower())
                if idx != -1:
                    hits.append((ent, (idx, idx + len(form))))
                    break
        hits.sort(key=lambda x: x[1][0])
        return hits

    def _match_predicate(self, between_text: str) -> Tuple[Optional[str], float]:
        for pred_name, pattern in self.PREDICATE_PATTERNS:
            if pattern.search(between_text):
                return pred_name, 0.91

        # OpenIE verb fallback if short linking phrase contains a verb cue
        verb_match = re.search(r"\b([a-z]{3,15}(?:s|ed|ing))\b", between_text.lower())
        if verb_match and len(between_text.split()) <= 5:
            verb = verb_match.group(1)
            if verb not in {"this", "that", "with", "from", "into", "during"}:
                return f"related_via_{verb}", 0.72

        return None, 0.0
