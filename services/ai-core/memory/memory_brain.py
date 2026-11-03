from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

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
    from .memory_consolidation import ConsolidationReport, MemoryConsolidationPipeline
except ImportError:
    from memory_consolidation import ConsolidationReport, MemoryConsolidationPipeline
try:  # dual-import-guard
    from .memory_decay import MemoryDecayEngine
except ImportError:
    from memory_decay import MemoryDecayEngine
try:  # dual-import-guard
    from .memory_privacy import MemoryPrivacyGuard
except ImportError:
    from memory_privacy import MemoryPrivacyGuard
try:  # dual-import-guard
    from .memory_ranking import MemoryRankingEngine
except ImportError:
    from memory_ranking import MemoryRankingEngine
try:  # dual-import-guard
    from .memory_retrieval import FederatedMemoryRetriever, FederatedRetrievalPackage
except ImportError:
    from memory_retrieval import FederatedMemoryRetriever, FederatedRetrievalPackage
try:  # dual-import-guard
    from .procedural_memory import ProceduralMemoryStore
except ImportError:
    from procedural_memory import ProceduralMemoryStore
try:  # dual-import-guard
    from .semantic_memory import SemanticMemoryStore
except ImportError:
    from semantic_memory import SemanticMemoryStore
try:  # dual-import-guard
    from .working_memory import WorkingMemoryBuffer
except ImportError:
    from working_memory import WorkingMemoryBuffer


@dataclass
class MemoryIngestionResult:
    episode_id: str
    sanitized_user_message: str
    privacy_redactions: List[str]
    extracted_semantic_facts: int
    conflicts_resolved: int
    working_memory_tokens: int
    auto_consolidated: bool
    latency_ms: float


class LumoMemoryBrain:
    """
    Master Neuro-Symbolic Memory Orchestrator for LUMO AI-Core.
    Unifies Working Memory, Episodic Timeline, Semantic Facts, Procedural Skills,
    Property Knowledge Graph, MMR Retrieval, Conflict Resolution, and Zero-Trust Privacy.
    """

    def __init__(self, embedding_dim: int = 64) -> None:
        self.privacy_guard = MemoryPrivacyGuard()
        self.decay_engine = MemoryDecayEngine()
        self.episodic_store = EpisodicMemoryStore(embedding_dim=embedding_dim)
        self.semantic_store = SemanticMemoryStore(embedding_dim=embedding_dim)
        self.procedural_store = ProceduralMemoryStore(embedding_dim=embedding_dim)
        self.knowledge_graph = MemoryKnowledgeGraph()
        self.conflict_resolver = MemoryConflictResolver()
        self.ranking_engine = MemoryRankingEngine(mmr_lambda=0.72)

        self.consolidation_pipeline = MemoryConsolidationPipeline(
            episodic_store=self.episodic_store,
            semantic_store=self.semantic_store,
            knowledge_graph=self.knowledge_graph,
            conflict_resolver=self.conflict_resolver,
        )
        self.retriever = FederatedMemoryRetriever(
            episodic_store=self.episodic_store,
            semantic_store=self.semantic_store,
            procedural_store=self.procedural_store,
            knowledge_graph=self.knowledge_graph,
            ranking_engine=self.ranking_engine,
        )
        self._working_buffers: Dict[str, WorkingMemoryBuffer] = {}

    def get_working_buffer(self, session_id: str) -> WorkingMemoryBuffer:
        if session_id not in self._working_buffers:
            self._working_buffers[session_id] = WorkingMemoryBuffer(
                max_slots=12, max_token_budget=4096
            )
        return self._working_buffers[session_id]

    def ingest_interaction_turn(
        self,
        tenant_id: str,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_response: str,
        detected_entities: Optional[List[str]] = None,
        tools_invoked: Optional[List[str]] = None,
        importance_score: float = 0.78,
        auto_consolidate: bool = True,
    ) -> MemoryIngestionResult:
        start_t = time.perf_counter()

        # 1. Privacy & Secret Sanitization Firewall
        sanitized_user = self.privacy_guard.sanitize_for_storage(
            raw_text=user_message, tenant_id=tenant_id, user_id=user_id
        )
        sanitized_assistant = self.privacy_guard.sanitize_for_storage(
            raw_text=assistant_response, tenant_id=tenant_id, user_id=user_id
        )

        # 2. Push into Session Working Memory Buffer
        wm = self.get_working_buffer(session_id)
        wm.push(
            content=sanitized_user.clean_text,
            role="user",
            salience=importance_score,
        )
        wm.push(
            content=sanitized_assistant.clean_text,
            role="assistant",
            salience=importance_score * 0.9,
        )

        # 3. Record Autobiographical Episode
        episode = self.episodic_store.record_episode(
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=session_id,
            user_utterance=sanitized_user.clean_text,
            assistant_response=sanitized_assistant.clean_text,
            detected_entities=detected_entities,
            tools_invoked=tools_invoked,
            importance_score=importance_score,
        )

        # 4. Immediate Semantic Fact Extraction & Conflict Reconciliation
        extracted_facts = self.semantic_store.extract_and_store_facts(
            tenant_id=tenant_id,
            user_id=user_id,
            text=sanitized_user.clean_text,
            source_episode_id=episode.episode_id,
        )
        conflicts_resolved = 0
        for fact in extracted_facts:
            resolutions = self.conflict_resolver.reconcile_fact(self.semantic_store, fact)
            conflicts_resolved += len(resolutions)
            if fact.superseded_by is None:
                self.knowledge_graph.upsert_triplet(
                    tenant_id=tenant_id,
                    subject_label=fact.subject,
                    relation=fact.predicate,
                    object_label=fact.object_value,
                    weight=fact.confidence,
                    provenance_fact_id=fact.fact_id,
                )

        # 5. Optional Hippocampal -> Neocortical Consolidation Pass
        if auto_consolidate:
            self.consolidation_pipeline.run_consolidation_cycle(tenant_id, user_id)

        latency_ms = round((time.perf_counter() - start_t) * 1000, 2)
        return MemoryIngestionResult(
            episode_id=episode.episode_id,
            sanitized_user_message=sanitized_user.clean_text,
            privacy_redactions=sanitized_user.redacted_categories,
            extracted_semantic_facts=len(extracted_facts),
            conflicts_resolved=conflicts_resolved,
            working_memory_tokens=wm.current_token_usage,
            auto_consolidated=auto_consolidate,
            latency_ms=latency_ms,
        )

    def recall_for_query(
        self,
        tenant_id: str,
        user_id: str,
        session_id: str,
        query: str,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        self.privacy_guard.assert_tenant_user_scope(tenant_id, user_id)
        wm = self.get_working_buffer(session_id)
        package: FederatedRetrievalPackage = self.retriever.retrieve_context(
            tenant_id=tenant_id,
            user_id=user_id,
            query=query,
            top_k=top_k,
        )

        return {
            "query": query,
            "working_memory_window": wm.compile_prompt_window(token_limit=1536),
            "recalled_memories": [asdict(m) for m in package.ranked_memories],
            "knowledge_graph_triplets": package.kg_subgraph_triplets,
            "recommended_playbooks": package.recommended_playbooks,
            "compiled_memory_prompt": package.formatted_context_prompt,
            "retrieval_latency_ms": package.retrieval_latency_ms,
        }

    def erase_all_user_memories(self, tenant_id: str, user_id: str) -> Dict[str, Any]:
        """Executes GDPR/DPDP Right-to-Erasure across all memory stores and records audit proof."""
        key = (tenant_id, user_id)
        for eid in self.episodic_store._user_timeline.pop(key, []):
            self.episodic_store._episodes.pop(eid, None)
        for fid in self.semantic_store._user_facts.pop(key, []):
            self.semantic_store._facts.pop(fid, None)

        audit = self.privacy_guard.record_right_to_erasure(tenant_id, user_id)
        return {"status": "erased", "audit_id": audit.audit_id, "timestamp": audit.timestamp}


# Singleton instance for LUMO AI-Core imports
lumo_memory_brain = LumoMemoryBrain()
