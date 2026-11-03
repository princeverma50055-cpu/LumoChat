from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List

try:  # dual-import-guard
    from .episodic_memory import EpisodicMemoryStore
except ImportError:
    from episodic_memory import EpisodicMemoryStore
try:  # dual-import-guard
    from .knowledge_graph import MemoryKnowledgeGraph
except ImportError:
    from knowledge_graph import MemoryKnowledgeGraph
try:  # dual-import-guard
    from .memory_ranking import MemoryRankingEngine, RankedMemoryCandidate
except ImportError:
    from memory_ranking import MemoryRankingEngine, RankedMemoryCandidate
try:  # dual-import-guard
    from .procedural_memory import ProceduralMemoryStore
except ImportError:
    from procedural_memory import ProceduralMemoryStore
try:  # dual-import-guard
    from .semantic_memory import SemanticMemoryStore
except ImportError:
    from semantic_memory import SemanticMemoryStore


@dataclass
class FederatedRetrievalPackage:
    query: str
    ranked_memories: List[RankedMemoryCandidate]
    kg_subgraph_triplets: List[str]
    recommended_playbooks: List[str]
    formatted_context_prompt: str
    retrieval_latency_ms: float


class FederatedMemoryRetriever:
    """
    Hybrid Vector + Lexical + Knowledge Graph retriever across all LUMO memory tiers.
    """

    def __init__(
        self,
        episodic_store: EpisodicMemoryStore,
        semantic_store: SemanticMemoryStore,
        procedural_store: ProceduralMemoryStore,
        knowledge_graph: MemoryKnowledgeGraph,
        ranking_engine: MemoryRankingEngine,
    ) -> None:
        self.episodic_store = episodic_store
        self.semantic_store = semantic_store
        self.procedural_store = procedural_store
        self.knowledge_graph = knowledge_graph
        self.ranking_engine = ranking_engine

    def retrieve_context(
        self,
        tenant_id: str,
        user_id: str,
        query: str,
        top_k: int = 8,
    ) -> FederatedRetrievalPackage:
        start_t = time.perf_counter()
        raw_candidates: List[RankedMemoryCandidate] = []

        # 1. Semantic Facts Retrieval
        for fact, score in self.semantic_store.search_facts(tenant_id, user_id, query, top_k=top_k):
            raw_candidates.append(
                RankedMemoryCandidate(
                    candidate_id=fact.fact_id,
                    memory_tier="semantic",
                    content=f"[FACT | {fact.category}] {fact.canonical_statement}",
                    embedding=fact.embedding,
                    semantic_relevance=score,
                    recency_score=0.85,
                    importance_score=fact.lifecycle.importance_score,
                    trust_score=fact.confidence,
                )
            )

        # 2. Episodic Memory Retrieval
        for ep, score in self.episodic_store.query_episodes(tenant_id, user_id, query, top_k=top_k):
            raw_candidates.append(
                RankedMemoryCandidate(
                    candidate_id=ep.episode_id,
                    memory_tier="episodic",
                    content=f"[EPISODE | {ep.chapter_id}] {ep.summary}",
                    embedding=ep.embedding,
                    semantic_relevance=score,
                    recency_score=0.90,
                    importance_score=ep.lifecycle.importance_score,
                    trust_score=0.88,
                )
            )

        # 3. Procedural Skill Playbooks
        playbooks: List[str] = []
        for skill, score in self.procedural_store.match_skills(tenant_id, query, top_k=2):
            steps_str = " -> ".join(skill.ordered_steps)
            playbook_line = f"{skill.name} (reliability={skill.bayesian_reliability:.2f}): {steps_str}"
            playbooks.append(playbook_line)
            raw_candidates.append(
                RankedMemoryCandidate(
                    candidate_id=skill.skill_id,
                    memory_tier="procedural",
                    content=f"[PLAYBOOK] {playbook_line}",
                    embedding=skill.embedding,
                    semantic_relevance=score,
                    recency_score=0.80,
                    importance_score=0.85,
                    trust_score=skill.bayesian_reliability,
                )
            )

        # 4. Knowledge Graph Personalized PageRank & Multi-Hop Subgraph
        seed_entities = self._extract_seed_entities(query)
        triplets = self.knowledge_graph.extract_ego_subgraph_triplets(
            tenant_id=tenant_id, seed_labels=seed_entities, max_hops=2
        )

        diversified = self.ranking_engine.score_and_diversify(raw_candidates, top_k=top_k)
        formatted_prompt = self._format_prompt(diversified, triplets)
        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)

        return FederatedRetrievalPackage(
            query=query,
            ranked_memories=diversified,
            kg_subgraph_triplets=triplets,
            recommended_playbooks=playbooks,
            formatted_context_prompt=formatted_prompt,
            retrieval_latency_ms=elapsed_ms,
        )

    @staticmethod
    def _extract_seed_entities(query: str) -> List[str]:
        tokens = [re.sub(r"[^a-zA-Z0-9_.\-]", "", w) for w in query.split()]
        seeds = [t for t in tokens if len(t) >= 3]
        if "user" not in [s.lower() for s in seeds]:
            seeds.insert(0, "user")
        return seeds[:6]

    @staticmethod
    def _format_prompt(
        ranked: List[RankedMemoryCandidate], triplets: List[str]
    ) -> str:
        sections: List[str] = []
        if ranked:
            lines = [
                f"{idx}. ({c.memory_tier.upper()} | mmr={c.mmr_score:.2f}) {c.content}"
                for idx, c in enumerate(ranked, start=1)
            ]
            sections.append("### Recalled Multi-Tier Memories\n" + "\n".join(lines))
        if triplets:
            sections.append("### Knowledge Graph Relational Triplets\n" + "\n".join(f"- {t}" for t in triplets[:8]))
        return "\n\n".join(sections) if sections else "No prior memories matched."
