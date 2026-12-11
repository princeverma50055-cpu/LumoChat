from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import re
from typing import Any, Dict, List, Literal, Optional
import uuid

from app.ai.client import ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.registry import model_registry

logger = logging.getLogger("lumo.ai.long_term_memory")

MemoryCategory = Literal["preference", "project", "fact", "instruction", "style"]
VALID_CATEGORIES = {"preference", "project", "fact", "instruction", "style"}
EMBED_DIM = 384

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_+#.-]{2,}")
_EXPLICIT_REMEMBER_PATTERNS = [
    re.compile(r"\b(?:remember that|yaad rakhna|note that)\s+(.{6,240})", re.IGNORECASE),
    re.compile(r"\b(?:my name is|mera naam)\s+([a-zA-Z0-9 ._-]{2,60})", re.IGNORECASE),
    re.compile(r"\b(?:i prefer|i always want|mujhe hamesha)\s+(.{6,200})", re.IGNORECASE),
    re.compile(r"\b(?:my stack is|i am building|i use)\s+(.{6,200})", re.IGNORECASE),
]


def compute_local_embedding(text: str, dim: int = EMBED_DIM) -> List[float]:
    """
    Deterministic, zero-dependency 384-dim hashed n-gram embedding.
    Works offline and aligns with pgvector cosine similarity semantics.
    """
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall((text or "").lower())
    if not tokens:
        return vec

    features: List[str] = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i + 1]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % dim
        sign = 1.0 if (val & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


@dataclass
class MemoryRecord:
    id: str
    user_id: str
    content: str
    category: MemoryCategory = "fact"
    importance: float = 0.7
    pinned: bool = False
    source: str = "manual"
    access_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    embedding: List[float] = field(default_factory=list)

    def to_public_dict(self, score: Optional[float] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id,
            "user_id": self.user_id,
            "content": self.content,
            "category": self.category,
            "importance": round(self.importance, 2),
            "pinned": self.pinned,
            "source": self.source,
            "access_count": self.access_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        if score is not None:
            out["relevance_score"] = round(score, 3)
        return out


class LongTermMemoryEngine:
    """
    Cross-Chat Long-Term Memory Manager for LUMO AI.
    Supports hybrid semantic + lexical recall, automatic deduplication,
    pinned memories, LLM/pattern extraction, and prompt-ready context injection.
    """

    def __init__(self, dedup_threshold: float = 0.88) -> None:
        self.dedup_threshold = dedup_threshold
        self._store: Dict[str, Dict[str, MemoryRecord]] = {}

    def _user_bucket(self, user_id: str) -> Dict[str, MemoryRecord]:
        uid = (user_id or "default").strip() or "default"
        if uid not in self._store:
            self._store[uid] = {}
        return self._store[uid]

    def add_memory(
        self,
        user_id: str,
        content: str,
        category: MemoryCategory = "fact",
        importance: float = 0.7,
        pinned: bool = False,
        source: str = "manual",
    ) -> MemoryRecord:
        clean_content = re.sub(r"\s+", " ", (content or "").strip())[:1000]
        if len(clean_content) < 3:
            raise ValueError("Memory content must be at least 3 characters.")

        cat: MemoryCategory = category if category in VALID_CATEGORIES else "fact"
        imp = max(0.1, min(1.0, float(importance)))
        emb = compute_local_embedding(clean_content)
        bucket = self._user_bucket(user_id)

        # Deduplication: merge if near-identical memory already exists
        for existing in bucket.values():
            sim = cosine_similarity(emb, existing.embedding)
            if sim >= self.dedup_threshold or existing.content.lower() == clean_content.lower():
                existing.content = clean_content
                existing.category = cat
                existing.importance = max(existing.importance, imp)
                existing.pinned = existing.pinned or pinned
                existing.updated_at = datetime.now(timezone.utc).isoformat()
                existing.embedding = emb
                return existing

        rec = MemoryRecord(
            id=f"mem-{uuid.uuid4().hex[:10]}",
            user_id=user_id,
            content=clean_content,
            category=cat,
            importance=imp,
            pinned=pinned,
            source=source,
            embedding=emb,
        )
        bucket[rec.id] = rec
        return rec

    def list_memories(
        self,
        user_id: str,
        category: Optional[str] = None,
        query: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        bucket = self._user_bucket(user_id)
        items = list(bucket.values())
        if category and category in VALID_CATEGORIES:
            items = [m for m in items if m.category == category]

        if query and query.strip():
            return self.recall(user_id=user_id, query=query, top_k=25, category=category)

        items.sort(key=lambda m: (m.pinned, m.importance, m.updated_at), reverse=True)
        return [m.to_public_dict() for m in items]

    def update_memory(
        self,
        user_id: str,
        memory_id: str,
        content: Optional[str] = None,
        category: Optional[MemoryCategory] = None,
        importance: Optional[float] = None,
        pinned: Optional[bool] = None,
    ) -> Optional[MemoryRecord]:
        rec = self._user_bucket(user_id).get(memory_id)
        if not rec:
            return None
        if content is not None:
            cleaned = re.sub(r"\s+", " ", content.strip())[:1000]
            if len(cleaned) >= 3:
                rec.content = cleaned
                rec.embedding = compute_local_embedding(cleaned)
        if category is not None and category in VALID_CATEGORIES:
            rec.category = category
        if importance is not None:
            rec.importance = max(0.1, min(1.0, float(importance)))
        if pinned is not None:
            rec.pinned = bool(pinned)
        rec.updated_at = datetime.now(timezone.utc).isoformat()
        return rec

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        return self._user_bucket(user_id).pop(memory_id, None) is not None

    def clear_memories(self, user_id: str) -> int:
        bucket = self._user_bucket(user_id)
        count = len(bucket)
        bucket.clear()
        return count

    def recall(
        self,
        user_id: str,
        query: str,
        top_k: int = 6,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        bucket = self._user_bucket(user_id)
        if not bucket:
            return []

        q_emb = compute_local_embedding(query)
        q_tokens = set(_TOKEN_RE.findall((query or "").lower()))

        scored: List[tuple[float, MemoryRecord]] = []
        for rec in bucket.values():
            if category and category in VALID_CATEGORIES and rec.category != category:
                continue
            sem_sim = max(0.0, cosine_similarity(q_emb, rec.embedding))
            rec_tokens = set(_TOKEN_RE.findall(rec.content.lower()))
            lex_overlap = (
                len(q_tokens & rec_tokens) / max(1, len(q_tokens))
                if q_tokens
                else 0.0
            )
            pin_boost = 0.30 if rec.pinned else 0.0
            final_score = min(
                1.0,
                (0.55 * sem_sim) + (0.25 * lex_overlap) + (0.20 * rec.importance) + pin_boost,
            )
            scored.append((final_score, rec))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        results: List[Dict[str, Any]] = []
        for score, rec in scored[: max(1, min(top_k, 25))]:
            rec.access_count += 1
            results.append(rec.to_public_dict(score=score))
        return results

    def build_memory_prompt_block(self, user_id: str, query: str, top_k: int = 6) -> str:
        recalled = self.recall(user_id=user_id, query=query, top_k=top_k)
        if not recalled:
            return ""
        lines = [
            f"- [{m['category'].upper()}{' | PINNED' if m['pinned'] else ''}] {m['content']}"
            for m in recalled
        ]
        return (
            "<user_long_term_memory>\n"
            + "\n".join(lines)
            + "\n</user_long_term_memory>"
        )

    def _extract_deterministic(self, text: str) -> List[Dict[str, Any]]:
        extracted: List[Dict[str, Any]] = []
        for pat in _EXPLICIT_REMEMBER_PATTERNS:
            for m in pat.finditer(text or ""):
                snippet = m.group(0).strip().rstrip(".")
                if len(snippet) >= 6:
                    cat: MemoryCategory = (
                        "preference"
                        if any(k in snippet.lower() for k in ("prefer", "always", "hamesha"))
                        else "project"
                        if any(k in snippet.lower() for k in ("stack", "building", "use"))
                        else "fact"
                    )
                    extracted.append({"content": snippet, "category": cat, "importance": 0.8})
        return extracted[:5]

    async def extract_from_text(
        self,
        user_id: str,
        text: str,
        model_slug: str = "lumo-lite",
    ) -> Dict[str, Any]:
        candidates: List[Dict[str, Any]] = []
        engine_used = "deterministic"

        if ai_client.is_configured():
            try:
                model = model_registry.get_model(model_slug)
                backend = ai_client.resolve_backend_type()
                url = ai_client._resolve_chat_completions_url(backend)
                http_client = ai_client._get_async_http()
                payload = {
                    "model": model.resolve_upstream_model(),
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Extract durable long-term user memories (preferences, tech stack, projects, facts) "
                                "from the text. Respond ONLY with JSON: "
                                '{"memories": [{"content": "...", "category": "preference|project|fact|instruction|style", "importance": 0.8}]}'
                            ),
                        },
                        {"role": "user", "content": text[:4000]},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 500,
                    "stream": False,
                }
                resp = await http_client.post(url, json=payload, timeout=20.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True))
                if resp.status_code < 400:
                    raw = str(
                        ((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content")
                        or ""
                    )
                    flt = ThinkTagStreamFilter()
                    cleaned = (flt.feed(raw) + flt.flush()).strip()
                    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
                    if match:
                        parsed = json.loads(match.group(0))
                        if isinstance(parsed.get("memories"), list):
                            candidates = parsed["memories"][:6]
                            engine_used = "llm"
            except Exception as exc:
                logger.warning("LLM memory extraction fell back to deterministic: %s", exc)

        if not candidates:
            candidates = self._extract_deterministic(text)

        saved: List[Dict[str, Any]] = []
        for item in candidates:
            if not isinstance(item, dict) or not item.get("content"):
                continue
            rec = self.add_memory(
                user_id=user_id,
                content=str(item["content"]),
                category=item.get("category", "fact"),
                importance=float(item.get("importance", 0.75)),
                source=f"auto_{engine_used}",
            )
            saved.append(rec.to_public_dict())

        return {"engine": engine_used, "saved_count": len(saved), "memories": saved}


long_term_memory = LongTermMemoryEngine()
