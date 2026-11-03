from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import List

try:  # dual-import-guard
    from .hybrid_retrieval import HybridFusedCandidate
except ImportError:
    from hybrid_retrieval import HybridFusedCandidate
try:  # dual-import-guard
    from .source_reliability import SourceReliabilityEvaluator
except ImportError:
    from source_reliability import SourceReliabilityEvaluator


@dataclass
class RerankedKnowledgePassage:
    chunk_id: str
    doc_id: str
    text: str
    cross_encoder_score: float
    source_trust_score: float
    final_calibrated_score: float
    supporting_kg_triplets: List[str] = field(default_factory=list)


class CrossEncoderRerankingEngine:
    """
    Second-stage Cross-Encoder passage reranker combining token-proximity interaction,
    bigram phrase overlap, and Bayesian source reliability weighting.
    """

    def __init__(self, source_evaluator: SourceReliabilityEvaluator) -> None:
        self.source_evaluator = source_evaluator

    def rerank(
        self,
        query: str,
        candidates: List[HybridFusedCandidate],
        top_k: int = 5,
    ) -> List[RerankedKnowledgePassage]:
        if not candidates:
            return []

        q_tokens = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 1]
        q_bigrams = {
            f"{q_tokens[i]}_{q_tokens[i+1]}" for i in range(len(q_tokens) - 1)
        }

        reranked: List[RerankedKnowledgePassage] = []
        for cand in candidates:
            d_tokens = [w.lower() for w in re.findall(r"\w+", cand.text) if len(w) > 1]
            d_bigrams = {
                f"{d_tokens[i]}_{d_tokens[i+1]}" for i in range(len(d_tokens) - 1)
            }

            unigram_cov = (
                len(set(q_tokens) & set(d_tokens)) / float(max(1, len(set(q_tokens))))
                if q_tokens
                else 0.0
            )
            bigram_cov = (
                len(q_bigrams & d_bigrams) / float(max(1, len(q_bigrams)))
                if q_bigrams
                else 0.0
            )
            span_proximity = self._compute_min_window_proximity(q_tokens, d_tokens)

            raw_ce_logit = (
                2.2 * unigram_cov
                + 1.8 * bigram_cov
                + 1.4 * span_proximity
                + 1.6 * cand.dense_score
                + 1.2 * cand.kg_alignment_score
                - 2.1
            )
            ce_prob = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, raw_ce_logit))))

            src_trust = self.source_evaluator.register_or_get_source(cand.doc_id).bayesian_trust_score
            final_sc = round(0.78 * ce_prob + 0.22 * src_trust, 4)

            reranked.append(
                RerankedKnowledgePassage(
                    chunk_id=cand.chunk_id,
                    doc_id=cand.doc_id,
                    text=cand.text,
                    cross_encoder_score=round(ce_prob, 4),
                    source_trust_score=src_trust,
                    final_calibrated_score=final_sc,
                    supporting_kg_triplets=cand.supporting_kg_triplets,
                )
            )

        reranked.sort(key=lambda r: r.final_calibrated_score, reverse=True)
        return reranked[:top_k]

    @staticmethod
    def _compute_min_window_proximity(q_tokens: List[str], d_tokens: List[str]) -> float:
        matched_positions = [i for i, tok in enumerate(d_tokens) if tok in q_tokens]
        if len(matched_positions) < 2:
            return 0.5 if matched_positions else 0.0
        span_width = matched_positions[-1] - matched_positions[0] + 1
        ideal_width = len(matched_positions)
        return round(min(1.0, ideal_width / float(max(1, span_width))), 4)
