from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:  # dual-import-guard
    from .episodic_memory import EpisodicMemoryStore
except ImportError:
    from episodic_memory import EpisodicMemoryStore
try:  # dual-import-guard
    from .memory_decay import MemoryDecayEngine, MemoryLifecycleState
except ImportError:
    from memory_decay import MemoryDecayEngine, MemoryLifecycleState


@dataclass
class SemanticFactRecord:
    fact_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = ""
    user_id: str = ""
    subject: str = "user"
    predicate: str = "states"
    object_value: str = ""
    canonical_statement: str = ""
    category: str = "general_fact"  # "preference", "tech_stack", "project_domain", "identity", "general_fact"
    confidence: float = 0.88
    source_episode_ids: List[str] = field(default_factory=list)
    superseded_by: Optional[str] = None
    embedding: List[float] = field(default_factory=list)
    lifecycle: MemoryLifecycleState = field(
        default_factory=lambda: MemoryLifecycleState(memory_id=str(uuid.uuid4()))
    )
    metadata: Dict[str, Any] = field(default_factory=dict)


class SemanticMemoryStore:
    """
    Long-term factual and conceptual knowledge store supporting structured
    Subject-Predicate-Object extraction and vector + lexical hybrid search.
    """

    EXTRACTION_RULES: List[Tuple[str, str, re.Pattern[str]]] = [
        (
            "identity",
            "has_name",
            re.compile(r"\b(?:my name is|i am called)\s+([A-Z][a-zA-Z\s]{1,40})", re.IGNORECASE),
        ),
        (
            "tech_stack",
            "uses_technology",
            re.compile(
                r"\b(?:my stack is|i use|we use|built with|developing with)\s+([^.!?\n]{3,120})",
                re.IGNORECASE,
            ),
        ),
        (
            "preference",
            "prefers",
            re.compile(
                r"\b(?:i prefer|always use|please remember to use|my preference is)\s+([^.!?\n]{3,120})",
                re.IGNORECASE,
            ),
        ),
        (
            "project_domain",
            "owns_project",
            re.compile(
                r"\b(?:my domain is|registered domain|working on project)\s+([a-zA-Z0-9._\-]{3,80})",
                re.IGNORECASE,
            ),
        ),
    ]

    def __init__(self, embedding_dim: int = 64) -> None:
        self.embedding_dim = embedding_dim
        self.decay_engine = MemoryDecayEngine()
        self._facts: Dict[str, SemanticFactRecord] = {}
        self._user_facts: Dict[Tuple[str, str], List[str]] = {}

    def upsert_fact(
        self,
        tenant_id: str,
        user_id: str,
        subject: str,
        predicate: str,
        object_value: str,
        category: str = "general_fact",
        confidence: float = 0.88,
        importance_score: float = 0.80,
        source_episode_id: Optional[str] = None,
        pinned: bool = False,
    ) -> SemanticFactRecord:
        subj_norm = subject.strip()
        pred_norm = predicate.strip().lower().replace(" ", "_")
        obj_norm = object_value.strip()
        statement = f"{subj_norm} {pred_norm.replace('_', ' ')} {obj_norm}"

        # Reinforce existing identical fact if already stored
        for fid in self._user_facts.get((tenant_id, user_id), []):
            existing = self._facts.get(fid)
            if (
                existing
                and existing.superseded_by is None
                and existing.subject.lower() == subj_norm.lower()
                and existing.predicate == pred_norm
                and existing.object_value.lower() == obj_norm.lower()
            ):
                self.decay_engine.reinforce_on_access(existing.lifecycle, importance_boost=0.05)
                existing.confidence = round(min(0.99, existing.confidence + 0.03), 4)
                if source_episode_id and source_episode_id not in existing.source_episode_ids:
                    existing.source_episode_ids.append(source_episode_id)
                return existing

        fact_id = str(uuid.uuid4())
        now = time.time()
        vec = EpisodicMemoryStore.compute_text_embedding(statement, self.embedding_dim)
        lifecycle = MemoryLifecycleState(
            memory_id=fact_id,
            created_at_ts=now,
            last_accessed_ts=now,
            access_timestamps=[now],
            importance_score=importance_score,
            pinned=pinned,
        )

        record = SemanticFactRecord(
            fact_id=fact_id,
            tenant_id=tenant_id,
            user_id=user_id,
            subject=subj_norm,
            predicate=pred_norm,
            object_value=obj_norm,
            canonical_statement=statement,
            category=category,
            confidence=confidence,
            source_episode_ids=[source_episode_id] if source_episode_id else [],
            embedding=vec,
            lifecycle=lifecycle,
        )

        self._facts[fact_id] = record
        self._user_facts.setdefault((tenant_id, user_id), []).append(fact_id)
        return record

    def extract_and_store_facts(
        self,
        tenant_id: str,
        user_id: str,
        text: str,
        source_episode_id: Optional[str] = None,
    ) -> List[SemanticFactRecord]:
        extracted: List[SemanticFactRecord] = []
        for category, predicate, pattern in self.EXTRACTION_RULES:
            for match in pattern.finditer(text):
                obj_val = match.group(1).strip(" .,;:")
                if len(obj_val) >= 2:
                    rec = self.upsert_fact(
                        tenant_id=tenant_id,
                        user_id=user_id,
                        subject="user",
                        predicate=predicate,
                        object_value=obj_val,
                        category=category,
                        confidence=0.90,
                        importance_score=0.85,
                        source_episode_id=source_episode_id,
                    )
                    extracted.append(rec)
        return extracted

    def search_facts(
        self,
        tenant_id: str,
        user_id: str,
        query: str,
        top_k: int = 6,
        include_superseded: bool = False,
    ) -> List[Tuple[SemanticFactRecord, float]]:
        q_vec = EpisodicMemoryStore.compute_text_embedding(query, self.embedding_dim)
        q_tokens = {w.lower().strip(".,?!") for w in query.split() if len(w) > 2}

        results: List[Tuple[SemanticFactRecord, float]] = []
        for fid in self._user_facts.get((tenant_id, user_id), []):
            fact = self._facts.get(fid)
            if fact is None:
                continue
            if not include_superseded and fact.superseded_by is not None:
                continue

            vec_sim = EpisodicMemoryStore.cosine_similarity(q_vec, fact.embedding)
            fact_tokens = {w.lower().strip(".,?!") for w in fact.canonical_statement.split() if len(w) > 2}
            lex_overlap = (
                len(q_tokens & fact_tokens) / float(max(1, len(q_tokens)))
                if q_tokens
                else 0.0
            )

            score = round(
                0.55 * vec_sim
                + 0.25 * min(1.0, lex_overlap * 1.5)
                + 0.20 * (fact.confidence * fact.lifecycle.importance_score),
                4,
            )
            results.append((fact, score))

        results.sort(key=lambda x: x[1], reverse=True)
        for fact, _ in results[:top_k]:
            self.decay_engine.reinforce_on_access(fact.lifecycle)
        return results[:top_k]

    def get_active_facts(self, tenant_id: str, user_id: str) -> List[SemanticFactRecord]:
        return [
            self._facts[fid]
            for fid in self._user_facts.get((tenant_id, user_id), [])
            if fid in self._facts and self._facts[fid].superseded_by is None
        ]
