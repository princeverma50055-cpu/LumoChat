from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:  # dual-import-guard
    from .contradiction_detector import KnowledgeContradictionDetector
except ImportError:
    from contradiction_detector import KnowledgeContradictionDetector
try:  # dual-import-guard
    from .fact_verifier import FactVerificationEngine, FactVerificationVerdict
except ImportError:
    from fact_verifier import FactVerificationEngine, FactVerificationVerdict
try:  # dual-import-guard
    from .hybrid_retrieval import HybridKnowledgeRetriever
except ImportError:
    from hybrid_retrieval import HybridKnowledgeRetriever
try:  # dual-import-guard
    from .knowledge_graph_builder import EnterpriseKnowledgeGraphBuilder, GraphCommunitySummary
except ImportError:
    from knowledge_graph_builder import EnterpriseKnowledgeGraphBuilder, GraphCommunitySummary
try:  # dual-import-guard
    from .knowledge_updater import IncrementalKnowledgeUpdater
except ImportError:
    from knowledge_updater import IncrementalKnowledgeUpdater
try:  # dual-import-guard
    from .reranking_engine import CrossEncoderRerankingEngine, RerankedKnowledgePassage
except ImportError:
    from reranking_engine import CrossEncoderRerankingEngine, RerankedKnowledgePassage
try:  # dual-import-guard
    from .semantic_search import DenseSemanticSearchEngine
except ImportError:
    from semantic_search import DenseSemanticSearchEngine
try:  # dual-import-guard
    from .source_reliability import SourceReliabilityEvaluator
except ImportError:
    from source_reliability import SourceReliabilityEvaluator
try:  # dual-import-guard
    from .temporal_knowledge import BiTemporalKnowledgeStore
except ImportError:
    from temporal_knowledge import BiTemporalKnowledgeStore


@dataclass
class MultiHopReasoningPath:
    hops: List[str]
    path_confidence: float
    explanation: str


@dataclass
class KnowledgeReasoningResponse:
    query: str
    inferred_paths: List[MultiHopReasoningPath]
    reranked_passages: List[RerankedKnowledgePassage]
    community_summaries: List[GraphCommunitySummary]
    fact_verification: Optional[FactVerificationVerdict]
    synthesized_knowledge_context: str
    latency_ms: float


class LumoKnowledgeReasoner:
    """
    Master Neuro-Symbolic Knowledge Engine uniting Entity/Relation Extraction,
    Bi-Temporal Ledger, Source Reliability, Contradiction Arbitration,
    BM25+Dense+KG Hybrid Retrieval, Cross-Encoder Reranking, and Multi-Hop Graph Reasoning.
    """

    def __init__(self) -> None:
        self.kg_builder = EnterpriseKnowledgeGraphBuilder()
        self.temporal_store = BiTemporalKnowledgeStore()
        self.source_evaluator = SourceReliabilityEvaluator()
        self.contradiction_detector = KnowledgeContradictionDetector()
        self.semantic_engine = DenseSemanticSearchEngine()

        self.updater = IncrementalKnowledgeUpdater(
            kg_builder=self.kg_builder,
            temporal_store=self.temporal_store,
            source_evaluator=self.source_evaluator,
            contradiction_detector=self.contradiction_detector,
        )
        self.hybrid_retriever = HybridKnowledgeRetriever(
            semantic_engine=self.semantic_engine,
            kg_builder=self.kg_builder,
        )
        self.reranker = CrossEncoderRerankingEngine(self.source_evaluator)
        self.fact_verifier = FactVerificationEngine(
            source_evaluator=self.source_evaluator,
            relation_extractor=self.kg_builder.relation_extractor,
            contradiction_detector=self.contradiction_detector,
        )

    def ingest_knowledge_document(
        self,
        tenant_id: str,
        doc_id: str,
        text: str,
        source_origin_url: str = "https://docs.projectxhub.in",
    ) -> Dict[str, Any]:
        receipt = self.updater.apply_document_update(
            tenant_id=tenant_id,
            source_id=doc_id,
            document_text=text,
            source_origin_url=source_origin_url,
        )
        # Index paragraphs into Dense + BM25 Hybrid Search
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 10]
        if not paragraphs and text.strip():
            paragraphs = [text.strip()]

        for idx, para in enumerate(paragraphs, start=1):
            self.semantic_engine.index_chunk(
                chunk_id=f"{doc_id}_chunk_{idx}",
                doc_id=doc_id,
                text=para,
            )

        return asdict(receipt)

    def reason_over_query(
        self,
        query: str,
        top_k: int = 5,
        max_hops: int = 3,
        verify_as_claim: bool = True,
    ) -> KnowledgeReasoningResponse:
        start_t = time.perf_counter()

        # 1. Extract query seed entities & run Beam-Search Multi-Hop Graph Traversal
        query_ents = self.kg_builder.entity_extractor.extract_entities(query)
        seed_ids = [e.entity_id for e in query_ents]
        paths = self.find_multi_hop_paths(seed_ids, max_hops=max_hops, beam_width=6)

        # 2. Hybrid BM25 + Dense + KG RRF Retrieval -> Cross-Encoder Reranking
        hybrid_cands = self.hybrid_retriever.retrieve_hybrid(query, top_k=top_k * 2)
        reranked = self.reranker.rerank(query, hybrid_cands, top_k=top_k)

        # 3. GraphRAG Label Propagation Community Summaries
        communities = self.kg_builder.detect_communities_label_propagation()[:3]

        # 4. Optional TruthFinder Claim Verification
        verdict = (
            self.fact_verifier.verify_claim(query, self.kg_builder.triples)
            if verify_as_claim
            else None
        )

        context_block = self._compile_knowledge_context(paths, reranked, communities, verdict)
        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)

        return KnowledgeReasoningResponse(
            query=query,
            inferred_paths=paths,
            reranked_passages=reranked,
            community_summaries=communities,
            fact_verification=verdict,
            synthesized_knowledge_context=context_block,
            latency_ms=elapsed_ms,
        )

    def find_multi_hop_paths(
        self,
        seed_entity_ids: List[str],
        max_hops: int = 3,
        beam_width: int = 6,
    ) -> List[MultiHopReasoningPath]:
        """
        Beam-search multi-hop graph traversal computing multiplicative path confidence
        with hop-decay factor 0.92^h.
        """
        active_beams: List[Tuple[str, List[str], float, set[str]]] = [
            (eid, [], 1.0, {eid}) for eid in seed_entity_ids if eid in self.kg_builder.entities
        ]
        discovered_paths: List[MultiHopReasoningPath] = []

        for hop_idx in range(1, max_hops + 1):
            next_beams: List[Tuple[str, List[str], float, set[str]]] = []
            hop_decay = 0.92 ** hop_idx

            for curr_id, trace_steps, prob, visited in active_beams:
                for rel in self.kg_builder.adj_out.get(curr_id, []):
                    if rel.object_id in visited:
                        continue
                    polarity = "NOT " if rel.is_negated else ""
                    step_str = f"({rel.subject_name}) --[{polarity}{rel.predicate}]--> ({rel.object_name})"
                    new_prob = round(prob * rel.confidence * hop_decay, 4)
                    new_steps = trace_steps + [step_str]

                    discovered_paths.append(
                        MultiHopReasoningPath(
                            hops=new_steps,
                            path_confidence=new_prob,
                            explanation=" => ".join(new_steps),
                        )
                    )
                    next_beams.append(
                        (rel.object_id, new_steps, new_prob, visited | {rel.object_id})
                    )

            next_beams.sort(key=lambda b: b[2], reverse=True)
            active_beams = next_beams[:beam_width]
            if not active_beams:
                break

        discovered_paths.sort(key=lambda p: p.path_confidence, reverse=True)
        return discovered_paths[:beam_width]

    @staticmethod
    def _compile_knowledge_context(
        paths: List[MultiHopReasoningPath],
        passages: List[RerankedKnowledgePassage],
        communities: List[GraphCommunitySummary],
        verdict: Optional[FactVerificationVerdict],
    ) -> str:
        blocks: List[str] = []
        if verdict and verdict.status != "INSUFFICIENT_EVIDENCE":
            blocks.append(f"### TruthFinder Claim Verification\n- {verdict.explanation}")
        if paths:
            path_lines = [f"- [conf={p.path_confidence:.2f}] {p.explanation}" for p in paths[:4]]
            blocks.append("### Multi-Hop Knowledge Graph Paths\n" + "\n".join(path_lines))
        if passages:
            pass_lines = [
                f"- [{idx}] (score={p.final_calibrated_score:.2f}, src={p.doc_id}) {p.text}"
                for idx, p in enumerate(passages, start=1)
            ]
            blocks.append("### Reranked Hybrid Evidence Passages\n" + "\n".join(pass_lines))
        if communities:
            comm_lines = [f"- {c.summary_text}" for c in communities]
            blocks.append("### GraphRAG Community Summaries\n" + "\n".join(comm_lines))

        return "\n\n".join(blocks) if blocks else "No knowledge context matched."


# Singleton instance for LUMO Knowledge Engine imports
lumo_knowledge_reasoner = LumoKnowledgeReasoner()
