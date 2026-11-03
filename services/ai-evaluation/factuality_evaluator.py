from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class AtomicFactAudit:
    fact_text: str
    is_supported: bool
    matched_source_index: int | None
    overlap_score: float


@dataclass
class FactualityReport:
    factscore_precision: float
    nugget_recall: float
    f1_factuality: float
    citation_attribution_precision: float
    total_atomic_facts: int
    supported_atomic_facts: int
    atomic_audits: List[AtomicFactAudit] = field(default_factory=list)


class FActScoreEvaluator:
    """
    Implements Min et al. FActScore atomic fact decomposition and source attribution auditing.
    """

    CITATION_TAG_RE = re.compile(r"\[(\d+)\]")

    def evaluate_factuality(
        self,
        response_text: str,
        knowledge_sources: List[str],
        required_reference_nuggets: List[str] | None = None,
    ) -> FactualityReport:
        atomic_facts = self._extract_atomic_propositions(response_text)
        if not atomic_facts:
            return FactualityReport(
                factscore_precision=1.0,
                nugget_recall=1.0,
                f1_factuality=1.0,
                citation_attribution_precision=1.0,
                total_atomic_facts=0,
                supported_atomic_facts=0,
            )

        source_token_sets = [
            {w.lower().strip(".,?!:;()[]\"'") for w in src.split() if len(w) > 2}
            for src in knowledge_sources
        ]

        audits: List[AtomicFactAudit] = []
        valid_citations = 0
        total_citations = 0

        for fact in atomic_facts:
            fact_tokens = {
                w.lower().strip(".,?!:;()[]\"'")
                for w in self.CITATION_TAG_RE.sub("", fact).split()
                if len(w) > 2
            }
            best_overlap = 0.0
            best_src_idx: int | None = None

            for idx, src_set in enumerate(source_token_sets, start=1):
                if not fact_tokens:
                    continue
                ov = len(fact_tokens & src_set) / float(len(fact_tokens))
                if ov > best_overlap:
                    best_overlap = ov
                    best_src_idx = idx

            is_sup = best_overlap >= 0.45
            audits.append(
                AtomicFactAudit(
                    fact_text=fact,
                    is_supported=is_sup,
                    matched_source_index=best_src_idx if is_sup else None,
                    overlap_score=round(best_overlap, 4),
                )
            )

            # Audit inline citation numbers [1], [2] in this atomic fact
            for cit_str in self.CITATION_TAG_RE.findall(fact):
                total_citations += 1
                c_idx = int(cit_str)
                if 1 <= c_idx <= len(source_token_sets):
                    cit_ov = (
                        len(fact_tokens & source_token_sets[c_idx - 1]) / float(max(1, len(fact_tokens)))
                    )
                    if cit_ov >= 0.35:
                        valid_citations += 1

        sup_count = sum(1 for a in audits if a.is_supported)
        precision = round(sup_count / float(len(audits)), 4)

        # Compute Nugget Recall against required reference facts
        nuggets = required_reference_nuggets or []
        if nuggets:
            resp_tokens = {w.lower().strip(".,?!") for w in response_text.split() if len(w) > 2}
            nugget_hits = 0
            for nug in nuggets:
                n_tokens = {w.lower().strip(".,?!") for w in nug.split() if len(w) > 2}
                if n_tokens and (len(n_tokens & resp_tokens) / float(len(n_tokens))) >= 0.50:
                    nugget_hits += 1
            recall = round(nugget_hits / float(len(nuggets)), 4)
        else:
            recall = precision

        f1 = (
            round((2.0 * precision * recall) / (precision + recall), 4)
            if (precision + recall) > 0
            else 0.0
        )
        cit_prec = (
            round(valid_citations / float(total_citations), 4)
            if total_citations > 0
            else 1.0
        )

        return FactualityReport(
            factscore_precision=precision,
            nugget_recall=recall,
            f1_factuality=f1,
            citation_attribution_precision=cit_prec,
            total_atomic_facts=len(audits),
            supported_atomic_facts=sup_count,
            atomic_audits=audits,
        )

    @staticmethod
    def _extract_atomic_propositions(text: str) -> List[str]:
        prose = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
        clauses = [
            c.strip()
            for c in re.split(r"(?<=[.!?])\s+|\n+|;\s+", prose)
            if len(c.split()) >= 4
        ]
        return clauses
