from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List

try:  # dual-import-guard
    from .knowledge_graph_builder import EnterpriseKnowledgeGraphBuilder
except ImportError:
    from knowledge_graph_builder import EnterpriseKnowledgeGraphBuilder
try:  # dual-import-guard
    from .semantic_search import DenseSemanticSearchEngine
except ImportError:
    from semantic_search import DenseSemanticSearchEngine


@dataclass
class HybridFusedCandidate:
    chunk_id: str
    doc_id: str
    text: str
    bm25_score: float = 0.0
    dense_score: float = 0.0
    kg_alignment_score: float = 0.0
    rrf_score: float = 0.0
    supporting_kg_triplets: List[str] = field(default_factory=list)


class HybridKnowledgeRetriever:
    """
    Tri-modal retriever fusing Okapi BM25, Dense Semantic Embeddings, and
    Knowledge Graph Relational Triplets via Weighted Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        semantic_engine: DenseSemanticSearchEngine,
        kg_builder: EnterpriseKnowledgeGraphBuilder,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        rrf_k: int = 60,
    ) -> None:
        self.semantic_engine = semantic_engine
        self.kg_builder = kg_builder
        self.k1 = bm25_k1
        self.b = bm25_b
        self.rrf_k = rrf_k

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int = 6,
        weights: Tuple[float, float, float] = (0.35, 0.45, 0.20),  # (BM25, Dense, KG)
    ) -> List[HybridFusedCandidate]:
        chunks = list(self.semantic_engine._chunks.values())
        if not chunks:
            return []

        # 1. Compute Okapi BM25 Scores across all indexed chunks
        bm25_scores = self._compute_bm25_scores(query, [c.text for c in chunks])
        bm25_ranked = sorted(
            range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True
        )
        bm25_rank_map = {chunks[idx].chunk_id: rank + 1 for rank, idx in enumerate(bm25_ranked)}

        # 2. Dense Semantic Ranking
        dense_hits = self.semantic_engine.search(query, top_k=len(chunks))
        dense_score_map = {h.chunk_id: h.final_semantic_score for h in dense_hits}
        dense_rank_map = {h.chunk_id: rank + 1 for rank, h in enumerate(dense_hits)}

        # 3. Knowledge Graph Entity & Triplet Overlap Ranking
        query_ents = {
            e.entity_id for e in self.kg_builder.entity_extractor.extract_entities(query)
        }
        kg_scores: Dict[str, float] = {}
        kg_triplets_map: Dict[str, List[str]] = {}

        for chunk in chunks:
            c_ent_objs = self.kg_builder.entity_extractor.extract_entities(chunk.text)
            c_ent_ids = {e.entity_id for e in c_ent_objs}
            matched_ids = query_ents & c_ent_ids

            triplets_found: List[str] = []
            for eid in matched_ids:
                for rel in self.kg_builder.adj_out.get(eid, []):
                    triplets_found.append(f"({rel.subject_name} --[{rel.predicate}]--> {rel.object_name})")
                for rel in self.kg_builder.adj_in.get(eid, []):
                    triplets_found.append(f"({rel.subject_name} --[{rel.predicate}]--> {rel.object_name})")

            kg_scores[chunk.chunk_id] = round(
                min(1.0, len(matched_ids) * 0.30 + len(triplets_found) * 0.15), 4
            )
            kg_triplets_map[chunk.chunk_id] = triplets_found[:5]

        kg_ranked = sorted(chunks, key=lambda c: kg_scores[c.chunk_id], reverse=True)
        kg_rank_map = {c.chunk_id: rank + 1 for rank, c in enumerate(kg_ranked)}

        # 4. Weighted Reciprocal Rank Fusion (RRF)
        w_bm25, w_dense, w_kg = weights
        fused: List[HybridFusedCandidate] = []

        for idx, chunk in enumerate(chunks):
            cid = chunk.chunk_id
            r_bm25 = bm25_rank_map.get(cid, len(chunks))
            r_dense = dense_rank_map.get(cid, len(chunks))
            r_kg = kg_rank_map.get(cid, len(chunks))

            rrf_val = (
                (w_bm25 / float(self.rrf_k + r_bm25))
                + (w_dense / float(self.rrf_k + r_dense))
                + (w_kg / float(self.rrf_k + r_kg))
            )

            fused.append(
                HybridFusedCandidate(
                    chunk_id=cid,
                    doc_id=chunk.doc_id,
                    text=chunk.text,
                    bm25_score=round(bm25_scores[idx], 4),
                    dense_score=dense_score_map.get(cid, 0.0),
                    kg_alignment_score=kg_scores[cid],
                    rrf_score=round(rrf_val, 6),
                    supporting_kg_triplets=kg_triplets_map[cid],
                )
            )

        fused.sort(key=lambda c: c.rrf_score, reverse=True)
        return fused[:top_k]

    def _compute_bm25_scores(self, query: str, docs: List[str]) -> List[float]:
        tokenized_docs = [[w.lower() for w in re.findall(r"\w+", d)] for d in docs]
        doc_lens = [len(d) for d in tokenized_docs]
        avgdl = (sum(doc_lens) / float(len(docs))) if docs else 1.0
        n_docs = len(docs)

        q_terms = [w.lower() for w in re.findall(r"\w+", query)]
        df: Dict[str, int] = {}
        for qt in set(q_terms):
            df[qt] = sum(1 for d in tokenized_docs if qt in d)

        scores: List[float] = []
        for idx, doc_tokens in enumerate(tokenized_docs):
            tf_counter = Counter(doc_tokens)
            dl = doc_lens[idx]
            doc_score = 0.0
            for qt in q_terms:
                f = tf_counter.get(qt, 0)
                if f == 0:
                    continue
                n_q = df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, avgdl)))
                doc_score += idf * ((f * (self.k1 + 1.0)) / denom)
            scores.append(doc_score)
        return scores
