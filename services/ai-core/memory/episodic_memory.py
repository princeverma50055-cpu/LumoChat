from __future__ import annotations

import hashlib
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:  # dual-import-guard
    from .memory_decay import MemoryDecayEngine, MemoryLifecycleState
except ImportError:
    from memory_decay import MemoryDecayEngine, MemoryLifecycleState


@dataclass
class EpisodeEvent:
    episode_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = ""
    user_id: str = ""
    session_id: str = ""
    chapter_id: str = ""
    user_utterance: str = ""
    assistant_response: str = ""
    summary: str = ""
    detected_entities: List[str] = field(default_factory=list)
    tools_invoked: List[str] = field(default_factory=list)
    outcome_status: str = "success"  # "success", "partial", "error"
    embedding: List[float] = field(default_factory=list)
    lifecycle: MemoryLifecycleState = field(
        default_factory=lambda: MemoryLifecycleState(memory_id=str(uuid.uuid4()))
    )
    metadata: Dict[str, Any] = field(default_factory=dict)


class EpisodicMemoryStore:
    """
    Autobiographical episodic memory with temporal event segmentation,
    deterministic feature hashing embeddings, and causal sequence recall.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        chapter_gap_seconds: float = 1800.0,  # 30 minutes gap starts a new chapter
    ) -> None:
        self.embedding_dim = embedding_dim
        self.chapter_gap_seconds = chapter_gap_seconds
        self.decay_engine = MemoryDecayEngine()
        self._episodes: Dict[str, EpisodeEvent] = {}
        self._user_timeline: Dict[Tuple[str, str], List[str]] = {}

    def record_episode(
        self,
        tenant_id: str,
        user_id: str,
        session_id: str,
        user_utterance: str,
        assistant_response: str,
        detected_entities: Optional[List[str]] = None,
        tools_invoked: Optional[List[str]] = None,
        outcome_status: str = "success",
        importance_score: float = 0.72,
        emotional_valence: float = 0.50,
        timestamp: Optional[float] = None,
    ) -> EpisodeEvent:
        now = timestamp if timestamp is not None else time.time()
        ep_id = str(uuid.uuid4())

        chapter_id = self._resolve_chapter_id(tenant_id, user_id, session_id, now)
        summary = self._build_episode_summary(user_utterance, assistant_response, tools_invoked or [])
        vec = self.compute_text_embedding(f"{user_utterance} {summary}", self.embedding_dim)

        lifecycle = MemoryLifecycleState(
            memory_id=ep_id,
            created_at_ts=now,
            last_accessed_ts=now,
            access_timestamps=[now],
            importance_score=importance_score,
            emotional_valence=emotional_valence,
        )

        episode = EpisodeEvent(
            episode_id=ep_id,
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=session_id,
            chapter_id=chapter_id,
            user_utterance=user_utterance.strip(),
            assistant_response=assistant_response.strip(),
            summary=summary,
            detected_entities=detected_entities or [],
            tools_invoked=tools_invoked or [],
            outcome_status=outcome_status,
            embedding=vec,
            lifecycle=lifecycle,
        )

        self._episodes[ep_id] = episode
        self._user_timeline.setdefault((tenant_id, user_id), []).append(ep_id)
        return episode

    def query_episodes(
        self,
        tenant_id: str,
        user_id: str,
        query_text: str,
        top_k: int = 5,
        start_ts: Optional[float] = None,
        end_ts: Optional[float] = None,
        entity_filter: Optional[str] = None,
    ) -> List[Tuple[EpisodeEvent, float]]:
        query_vec = self.compute_text_embedding(query_text, self.embedding_dim)
        ep_ids = self._user_timeline.get((tenant_id, user_id), [])
        scored: List[Tuple[EpisodeEvent, float]] = []
        now = time.time()

        for eid in ep_ids:
            ep = self._episodes.get(eid)
            if ep is None:
                continue
            if start_ts is not None and ep.lifecycle.created_at_ts < start_ts:
                continue
            if end_ts is not None and ep.lifecycle.created_at_ts > end_ts:
                continue
            if entity_filter and entity_filter.lower() not in [e.lower() for e in ep.detected_entities]:
                continue

            sim = self.cosine_similarity(query_vec, ep.embedding)
            vitality = self.decay_engine.evaluate_vitality(ep.lifecycle, now).combined_vitality
            hybrid_score = round(0.65 * sim + 0.35 * vitality, 4)
            scored.append((ep, hybrid_score))

        scored.sort(key=lambda x: x[1], reverse=True)
        for ep, _ in scored[:top_k]:
            self.decay_engine.reinforce_on_access(ep.lifecycle, current_ts=now)

        return scored[:top_k]

    def list_unconsolidated_episodes(
        self, tenant_id: str, user_id: str, min_vitality: float = 0.40
    ) -> List[EpisodeEvent]:
        ep_ids = self._user_timeline.get((tenant_id, user_id), [])
        results: List[EpisodeEvent] = []
        now = time.time()
        for eid in ep_ids:
            ep = self._episodes.get(eid)
            if ep and not ep.metadata.get("consolidated", False):
                vit = self.decay_engine.evaluate_vitality(ep.lifecycle, now).combined_vitality
                if vit >= min_vitality:
                    results.append(ep)
        return results

    def _resolve_chapter_id(
        self, tenant_id: str, user_id: str, session_id: str, now: float
    ) -> str:
        timeline = self._user_timeline.get((tenant_id, user_id), [])
        if not timeline:
            return f"chap_{session_id[:8]}_1"

        last_ep = self._episodes.get(timeline[-1])
        if last_ep is None:
            return f"chap_{session_id[:8]}_1"

        if (
            last_ep.session_id == session_id
            and (now - last_ep.lifecycle.created_at_ts) <= self.chapter_gap_seconds
        ):
            return last_ep.chapter_id

        seq_num = len(timeline) + 1
        return f"chap_{session_id[:8]}_{seq_num}"

    @staticmethod
    def _build_episode_summary(user_msg: str, assistant_msg: str, tools: List[str]) -> str:
        u_short = " ".join(user_msg.strip().split())[:110]
        a_short = " ".join(assistant_msg.strip().split())[:140]
        tool_tag = f" [Tools: {', '.join(tools)}]" if tools else ""
        return f"User asked: '{u_short}' -> Assistant resolved: '{a_short}'{tool_tag}"

    @staticmethod
    def compute_text_embedding(text: str, dim: int = 64) -> List[float]:
        """Deterministic signed feature-hashing L2-normalized embedding vector."""
        vec = [0.0] * dim
        tokens = [t.lower().strip(".,?!:;()[]\"'") for t in text.split() if len(t) > 1]
        if not tokens:
            vec[0] = 1.0
            return vec

        # Unigrams + Bigrams for phrase sensitivity
        features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]

    @staticmethod
    def cosine_similarity(v1: List[float], v2: List[float]) -> float:
        if not v1 or not v2 or len(v1) != len(v2):
            return 0.0
        dot = sum(a * b for a, b in zip(v1, v2))
        n1 = math.sqrt(sum(a * a for a in v1)) or 1.0
        n2 = math.sqrt(sum(b * b for b in v2)) or 1.0
        return round(max(0.0, min(1.0, (dot / (n1 * n2) + 1.0) / 2.0)), 4)
