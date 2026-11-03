from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List

try:  # dual-import-guard
    from .episodic_memory import EpisodicMemoryStore
except ImportError:
    from episodic_memory import EpisodicMemoryStore
try:  # dual-import-guard
    from .knowledge_graph import MemoryKnowledgeGraph
except ImportError:
    from knowledge_graph import MemoryKnowledgeGraph
try:  # dual-import-guard
    from .memory_conflict_resolver import MemoryConflictResolver
except ImportError:
    from memory_conflict_resolver import MemoryConflictResolver
try:  # dual-import-guard
    from .semantic_memory import SemanticMemoryStore
except ImportError:
    from semantic_memory import SemanticMemoryStore


@dataclass
class ConsolidationReport:
    episodes_scanned: int
    semantic_facts_distilled: int
    kg_triplets_linked: int
    conflicts_resolved: int
    episodes_marked_consolidated: int
    elapsed_ms: float


class MemoryConsolidationPipeline:
    """
    Transfers salient patterns from short-term Episodic Memory into long-term
    Semantic Memory and the Knowledge Graph.
    """

    def __init__(
        self,
        episodic_store: EpisodicMemoryStore,
        semantic_store: SemanticMemoryStore,
        knowledge_graph: MemoryKnowledgeGraph,
        conflict_resolver: MemoryConflictResolver,
    ) -> None:
        self.episodic_store = episodic_store
        self.semantic_store = semantic_store
        self.knowledge_graph = knowledge_graph
        self.conflict_resolver = conflict_resolver

    def run_consolidation_cycle(
        self, tenant_id: str, user_id: str
    ) -> ConsolidationReport:
        start_t = time.perf_counter()
        pending_episodes = self.episodic_store.list_unconsolidated_episodes(tenant_id, user_id)

        facts_count = 0
        triplets_count = 0
        conflicts_count = 0
        consolidated_ep_count = 0

        for ep in pending_episodes:
            combined_text = f"{ep.user_utterance}. {ep.summary}"
            new_facts = self.semantic_store.extract_and_store_facts(
                tenant_id=tenant_id,
                user_id=user_id,
                text=combined_text,
                source_episode_id=ep.episode_id,
            )

            for fact in new_facts:
                facts_count += 1
                resolutions = self.conflict_resolver.reconcile_fact(self.semantic_store, fact)
                conflicts_count += len(resolutions)

                if fact.superseded_by is None:
                    self.knowledge_graph.upsert_triplet(
                        tenant_id=tenant_id,
                        subject_label=fact.subject,
                        relation=fact.predicate,
                        object_label=fact.object_value,
                        weight=fact.confidence,
                        provenance_fact_id=fact.fact_id,
                    )
                    triplets_count += 1

            # Also link co-occurring entities detected in the episode
            entities = ep.detected_entities
            for i in range(len(entities) - 1):
                self.knowledge_graph.upsert_triplet(
                    tenant_id=tenant_id,
                    subject_label=entities[i],
                    relation="co_occurs_with",
                    object_label=entities[i + 1],
                    weight=0.70,
                )
                triplets_count += 1

            ep.metadata["consolidated"] = True
            consolidated_ep_count += 1

        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)
        return ConsolidationReport(
            episodes_scanned=len(pending_episodes),
            semantic_facts_distilled=facts_count,
            kg_triplets_linked=triplets_count,
            conflicts_resolved=conflicts_count,
            episodes_marked_consolidated=consolidated_ep_count,
            elapsed_ms=elapsed_ms,
        )
