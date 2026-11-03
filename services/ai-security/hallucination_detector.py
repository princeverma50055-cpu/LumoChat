from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Set


@dataclass
class ClaimAuditItem:
    claim_sentence: str
    grounding_score: float
    unverified_numbers: List[str] = field(default_factory=list)
    novel_proper_entities: List[str] = field(default_factory=list)
    is_supported: bool = True


@dataclass
class HallucinationAuditReport:
    is_hallucinated: bool
    overall_faithfulness_score: float
    unsupported_claim_count: int
    total_claims_checked: int
    claim_audits: List[ClaimAuditItem] = field(default_factory=list)


class HallucinationDetector:
    """
    Audits LLM responses against retrieved RAG / Working Memory context chunks
    to detect fabricated numbers, ungrounded named entities, and unsupported claims.
    """

    NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
    ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_\-]{2,}\b")
    COMMON_SENTENCE_STARTERS = {
        "The", "This", "That", "In", "On", "For", "With", "To", "From", "By",
        "When", "While", "However", "Therefore", "Ensure", "Use", "Step", "Note",
    }

    def __init__(self, faithfulness_threshold: float = 0.65) -> None:
        self.faithfulness_threshold = faithfulness_threshold

    def audit_response_grounding(
        self,
        response_text: str,
        evidence_passages: List[str],
        user_query: str = "",
    ) -> HallucinationAuditReport:
        if not evidence_passages:
            return HallucinationAuditReport(
                is_hallucinated=False,
                overall_faithfulness_score=1.0,
                unsupported_claim_count=0,
                total_claims_checked=0,
            )

        full_source = " ".join(evidence_passages + [user_query])
        source_tokens = {w.lower().strip(".,?!:;()[]\"'") for w in full_source.split() if len(w) > 2}
        source_numbers = set(self.NUMBER_RE.findall(full_source))
        source_entities = {m.lower() for m in self.ENTITY_RE.findall(full_source)}

        # Split response into declarative factual sentences (skip code fences)
        prose_only = re.sub(r"```.*?```", " ", response_text, flags=re.DOTALL)
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", prose_only)
            if len(s.split()) >= 5
        ]

        audits: List[ClaimAuditItem] = []
        for sent in sentences:
            sent_tokens = {w.lower().strip(".,?!:;()[]\"'") for w in sent.split() if len(w) > 2}
            overlap = (
                len(sent_tokens & source_tokens) / float(max(1, len(sent_tokens)))
                if sent_tokens
                else 1.0
            )

            # Check numbers in claim against source numbers (allow small list indices 1..5)
            sent_nums = [
                n for n in self.NUMBER_RE.findall(sent)
                if n not in {"1", "2", "3", "4", "5"}
            ]
            unverified_nums = [n for n in sent_nums if n not in source_numbers]

            # Check capitalized proper nouns not present in source evidence
            raw_ents = [
                e for e in self.ENTITY_RE.findall(sent)
                if e not in self.COMMON_SENTENCE_STARTERS
            ]
            novel_ents = [e for e in raw_ents if e.lower() not in source_entities]

            num_penalty = min(0.45, len(unverified_nums) * 0.25)
            ent_penalty = min(0.35, len(novel_ents) * 0.15)
            base_support = min(1.0, overlap * 1.65)
            score = round(max(0.0, base_support - num_penalty - ent_penalty), 4)
            supported = score >= 0.45 and len(unverified_nums) == 0

            audits.append(
                ClaimAuditItem(
                    claim_sentence=sent,
                    grounding_score=score,
                    unverified_numbers=unverified_nums,
                    novel_proper_entities=novel_ents,
                    is_supported=supported,
                )
            )

        if not audits:
            return HallucinationAuditReport(
                is_hallucinated=False,
                overall_faithfulness_score=1.0,
                unsupported_claim_count=0,
                total_claims_checked=0,
            )

        overall_score = round(sum(a.grounding_score for a in audits) / float(len(audits)), 4)
        unsupported_cnt = sum(1 for a in audits if not a.is_supported)

        return HallucinationAuditReport(
            is_hallucinated=(overall_score < self.faithfulness_threshold),
            overall_faithfulness_score=overall_score,
            unsupported_claim_count=unsupported_cnt,
            total_claims_checked=len(audits),
            claim_audits=audits,
        )
