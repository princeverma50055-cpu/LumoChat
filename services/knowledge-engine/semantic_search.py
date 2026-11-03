from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:  # dual-import-guard
    from .entity_extractor import TypedEntityExtractor
except ImportError:
    from entity_extractor import TypedEntityExtractor


@dataclass
class SemanticDocumentChunk:
    chunk_id: str
    doc_id: str
    text: str
    embedding: List[float]
    entities: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SemanticSearchHit:
    chunk_id: str
    doc_id: str
    text: str
    cosine_similarity: float
    entity_boost: float
    final_semantic_score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class DenseSemanticSearchEngine:
    """
    Dense vector search engine with HyDE query expansion and entity-salience boosting.
    """

    SYNONYM_EXPANSIONS: Dict[str, List[str]] = {
        "auth": ["authentication", "jwt", "argon2id", "session", "rbac"],
        "db": ["database", "postgresql", "pgvector", "sqlalchemy"],
        "rag": ["retrieval", "embeddings", "chunking", "cosine", "hnsw"],
        "speed": ["latency", "throughput", "optimization", "ttft", "speculative"],
        "payment": ["billing", "razorpay", "subscription", "invoice", "inr"],
    }

    def __init__(self, embedding_dim: int = 64) -> None:
        self.embedding_dim = embedding_dim
        self.entity_extractor = TypedEntityExtractor(embedding_dim=embedding_dim)
        self._chunks: Dict[str, SemanticDocumentChunk] = {}

    def index_chunk(
        self,
        chunk_id: str,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SemanticDocumentChunk:
        ents = [e.canonical_name for e in self.entity_extractor.extract_entities(text)]
        vec = TypedEntityExtractor.compute_entity_embedding(text, self.embedding_dim)
        chunk = SemanticDocumentChunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            text=text.strip(),
            embedding=vec,
            entities=ents,
            metadata=metadata or {},
        )
        self._chunks[chunk_id] = chunk
        return chunk

    def search(
        self,
        query: str,
        top_k: int = 6,
        use_hyde_expansion: bool = True,
    ) -> List[SemanticSearchHit]:
        expanded_query = self.expand_query_with_hyde(query) if use_hyde_expansion else query
        q_vec = TypedEntityExtractor.compute_entity_embedding(expanded_query, self.embedding_dim)
        q_ents = {e.canonical_name.lower() for e in self.entity_extractor.extract_entities(query)}

        hits: List[SemanticSearchHit] = []
        for chunk in self._chunks.values():
            cos_sim = self._cosine_similarity(q_vec, chunk.embedding)
            c_ents = {e.lower() for e in chunk.entities}
            overlap = len(q_ents & c_ents)
            ent_boost = min(0.20, overlap * 0.08)

            final_sc = round(min(1.0, cos_sim + ent_boost), 4)
            hits.append(
                SemanticSearchHit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.text,
                    cosine_similarity=cos_sim,
                    entity_boost=round(ent_boost, 4),
                    final_semantic_score=final_sc,
                    metadata=chunk.metadata,
                )
            )

        hits.sort(key=lambda h: h.final_semantic_score, reverse=True)
        return hits[:top_k]

    def expand_query_with_hyde(self, query: str) -> str:
        words = [w.lower().strip(".,?!") for w in query.split()]
        expansions: List[str] = [query]
        for w in words:
            if w in self.SYNONYM_EXPANSIONS:
                expansions.extend(self.SYNONYM_EXPANSIONS[w])
        return " ".join(expansions)

    @staticmethod
    def _cosine_similarity(v1: List[float], v2: List[float]) -> float:
        dot = sum(a * b for a, b in zip(v1, v2))
        n1 = math.sqrt(sum(a * a for a in v1)) or 1.0
        n2 = math.sqrt(sum(b * b for b in v2)) or 1.0
        return round(max(0.0, min(1.0, (dot / (n1 * n2) + 1.0) / 2.0)), 4)
