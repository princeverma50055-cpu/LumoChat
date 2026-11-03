from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

try:  # dual-import-guard
    from .episodic_memory import EpisodicMemoryStore
except ImportError:
    from episodic_memory import EpisodicMemoryStore


@dataclass
class RankedMemoryCandidate:
    candidate_id: str
    memory_tier: str  # "semantic", "episodic", "procedural", "knowledge_graph", "working"
    content: str
    embedding: List[float]
    semantic_relevance: float = 0.80
    recency_score: float = 0.80
    importance_score: float = 0.80
    trust_score: float = 0.90
    composite_score: float = 0.0
    mmr_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class MemoryRankingEngine:
    """
    Multi-objective memory ranker combining Reciprocal Rank Fusion (RRF)
    and Maximal Marginal Relevance (MMR) to prevent redundant context injection.
    """

    def __init__(self, mmr_lambda: float = 0.72) -> None:
        self.mmr_lambda = mmr_lambda

    def score_and_diversify(
        self,
        candidates: List[RankedMemoryCandidate],
        top_k: int = 8,
    ) -> List[RankedMemoryCandidate]:
        if not candidates:
            return []

        # 1. Compute multi-factor composite relevance score
        for cand in candidates:
            cand.composite_score = round(
                0.45 * cand.semantic_relevance
                + 0.20 * cand.recency_score
                + 0.20 * cand.importance_score
                + 0.15 * cand.trust_score,
                4,
            )

        # 2. Apply Greedy Maximal Marginal Relevance (MMR) selection
        remaining = sorted(candidates, key=lambda c: c.composite_score, reverse=True)
        selected: List[RankedMemoryCandidate] = []

        while remaining and len(selected) < top_k:
            if not selected:
                first = remaining.pop(0)
                first.mmr_score = first.composite_score
                selected.append(first)
                continue

            best_idx = 0
            best_mmr = -1e9

            for idx, cand in enumerate(remaining):
                max_sim_to_selected = max(
                    EpisodicMemoryStore.cosine_similarity(cand.embedding, s.embedding)
                    for s in selected
                )
                mmr_val = (
                    self.mmr_lambda * cand.composite_score
                    - (1.0 - self.mmr_lambda) * max_sim_to_selected
                )
                if mmr_val > best_mmr:
                    best_mmr = mmr_val
                    best_idx = idx

            winner = remaining.pop(best_idx)
            winner.mmr_score = round(best_mmr, 4)
            selected.append(winner)

        return selected
