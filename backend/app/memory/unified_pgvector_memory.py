from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from app.security.privacy_vault import EphemeralVaultSession, VAULT_TOKEN_RE

logger = logging.getLogger("lumo.memory.unified_pgvector")

EMBEDDING_DIM = 256

_RE_CREDENTIAL_SECRET = re.compile(
    r"(?i)\b(?:password|passcode|passwd|mpin|cvv|otp|secret\s*key|private\s*key|api\s*key|access\s*token)\b[\s:=]*(?:is|hai)?[\s:=]*\S+"
)

_RE_FORGET_RECENT = re.compile(
    r"(?i)^\s*(?:yeh|ye|isko|ise|isey|this|that|last\s+memory|pichli\s+baat)\s+"
    r"(?:bhool\s*jao|bhul\s*jao|forget(?:\s+karo)?|mita\s*do|delete\s+karo)\s*[.!?]*$"
)
_RE_FORGET_TOPIC_PREFIX = re.compile(
    r"(?i)\b(?:bhool\s*jao|bhul\s*jao|forget\s+(?:about|that|my)?|delete\s+(?:the\s+)?memory(?:\s+about)?)\s+(.+)$"
)
_RE_FORGET_TOPIC_SUFFIX = re.compile(
    r"(?i)^(.{3,180}?)\s+(?:ko\s+|ke\s+baare\s+mein\s+)?(?:bhool\s*jao|bhul\s*jao|yaad\s+mat\s+rakhna)\s*[.!?]*$"
)
_RE_EXPLICIT_REMEMBER = re.compile(
    r"(?i)^\s*(?:hamesha\s+yaad\s+rakhna|yaad\s+rakhna|remember\s+that|remember\s+my|remember|pin\s+memory|pin\s+this)\s*[:,-]?\s*(.+)$"
)

_AUTO_EXTRACT_RULES: List[Tuple[str, re.Pattern[str], bool]] = [
    (
        "correction",
        re.compile(
            r"(?i)\b(?:don'?t\s+use\s+bullet\s+walls|no\s+bullet\s+walls|code\s+in\s+[A-Za-z0-9#+.-]+"
            r"|always\s+(?:reply|respond|answer|write)\s+in\s+[A-Za-z ]{3,32}"
            r"|hamesha\s+[A-Za-z ]{3,32}\s+mein\s+(?:reply|jawab|bolo|likho)"
            r"|short\s+answers?\s+(?:do|dena|pasand|prefer)|keep\s+answers?\s+(?:short|concise|detailed))\b"
        ),
        False,
    ),
    (
        "identity",
        re.compile(
            r"(?i)\b(?:my\s+name\s+is\s+[A-Za-z ]{2,40}|mera\s+naam\s+[A-Za-z ]{2,40}\s+hai"
            r"|i\s+live\s+in\s+[A-Za-z ,]{2,40}|main\s+[A-Za-z ]{2,35}\s+(?:se\s+hoon|mein\s+rehta\s+hoon))\b"
        ),
        False,
    ),
    (
        "people",
        re.compile(
            r"(?i)\b(?:my\s+(?:ca|client|team|designer|developer|manager)\s+(?:is|name\s+is)\s+[^.!?\n]{2,60}"
            r"|mera\s+(?:ca|client|team)\s+[^.!?\n]{2,60})\b"
        ),
        False,
    ),
    (
        "project",
        re.compile(
            r"(?i)\b(?:i(?:'m|\s+am)\s+building\s+[^.!?\n]{3,80}|my\s+project\s+is\s+[^.!?\n]{3,80}"
            r"|hum\s+[^.!?\n]{3,70}\s+bana\s+rahe\s+hain)\b"
        ),
        False,
    ),
]

_STOP_WORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "have", "your", "into",
    "hai", "hain", "aur", "mein", "karo", "kya", "mujhe", "mera", "meri", "about",
})


def compute_bilingual_embedding(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    vec = [0.0] * dim
    norm = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not norm:
        return vec

    words = [w for w in re.findall(r"[a-z0-9\u0900-\u097f]{2,}", norm) if w not in _STOP_WORDS]
    features: List[Tuple[str, float]] = []
    for w in words:
        features.append((f"w:{w}", 2.0))
        if len(w) >= 4:
            for i in range(len(w) - 2):
                features.append((f"g:{w[i:i+3]}", 0.65))
    for i in range(len(words) - 1):
        features.append((f"b:{words[i]}_{words[i+1]}", 1.35))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 8) & 1) else -1.0
        vec[idx] += sign * weight

    mag = math.sqrt(sum(v * v for v in vec))
    if mag > 1e-9:
        vec = [round(v / mag, 6) for v in vec]
    return vec


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def _vector_to_pg_literal(vec: List[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def contains_forbidden_pii_or_secret(text: str) -> Tuple[bool, Optional[str]]:
    if not text:
        return False, None
    if VAULT_TOKEN_RE.search(text):
        return True, "vaulted_pii_placeholder"
    if _RE_CREDENTIAL_SECRET.search(text):
        return True, "credential_or_password"

    vault = EphemeralVaultSession()
    vault.redact_text(text)
    redacted_count = vault.total_redacted
    summary = vault.get_public_summary()
    vault.wipe()
    if redacted_count > 0:
        cats = ",".join(c["code"] for c in summary.get("categories", []))
        return True, f"pii_detected:{cats or 'SENSITIVE'}"
    return False, None


def classify_memory_category(text: str) -> str:
    q = (text or "").lower()
    if re.search(r"\b(don'?t|never|always|bullet|typescript|python|hinglish|hindi|english|tone|short|concise)\b", q):
        return "correction"
    if re.search(r"\b(ca\b|client|team|manager|wife|husband|friend|brother|sister|boss|sir)\b", q):
        return "people"
    if re.search(r"\b(project|lumochat|projectx|app|repo|startup|saas|launch|render|vercel)\b", q):
        return "project"
    if re.search(r"\b(my name|mera naam|i live|city|from |se hoon|rehta hoon)\b", q):
        return "identity"
    return "preference"


@dataclass
class MemoryRecord:
    memory_id: str
    user_id: str
    category: str
    content: str
    pinned: bool
    source_conversation_id: Optional[str]
    score: float
    created_at: str
    updated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "user_id": self.user_id,
            "category": self.category,
            "content": self.content,
            "pinned": self.pinned,
            "source_conversation_id": self.source_conversation_id,
            "score": round(self.score, 4),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


_PG_TABLES_VECTOR = f"""
CREATE TABLE IF NOT EXISTS lumo_unified_memories (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    category TEXT NOT NULL DEFAULT 'preference',
    content TEXT NOT NULL,
    pinned BOOLEAN NOT NULL DEFAULT FALSE,
    source_conversation_id TEXT,
    embedding vector({EMBEDDING_DIM}),
    embedding_json TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_used_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_lumo_umem_user ON lumo_unified_memories (user_id, pinned DESC, updated_at DESC);

CREATE TABLE IF NOT EXISTS lumo_memory_settings (
    user_id TEXT PRIMARY KEY,
    memory_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

_PG_TABLES_PLAIN = """
CREATE TABLE IF NOT EXISTS lumo_unified_memories (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    category TEXT NOT NULL DEFAULT 'preference',
    content TEXT NOT NULL,
    pinned BOOLEAN NOT NULL DEFAULT FALSE,
    source_conversation_id TEXT,
    embedding_json TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_used_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_lumo_umem_user ON lumo_unified_memories (user_id, pinned DESC, updated_at DESC);

CREATE TABLE IF NOT EXISTS lumo_memory_settings (
    user_id TEXT PRIMARY KEY,
    memory_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

_SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS lumo_unified_memories (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    category TEXT NOT NULL DEFAULT 'preference',
    content TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    source_conversation_id TEXT,
    embedding_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_used_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lumo_umem_user ON lumo_unified_memories (user_id, pinned DESC, updated_at DESC);

CREATE TABLE IF NOT EXISTS lumo_memory_settings (
    user_id TEXT PRIMARY KEY,
    memory_enabled INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);
"""


class UnifiedPgVectorMemoryStore:
    def __init__(self) -> None:
        self._pg_pool: Any = None
        self._pgvector_enabled = False
        self._pg_initialized = False
        self._sqlite_path = Path(
            os.getenv("LUMO_MEMORY_SQLITE_PATH", "/tmp/lumo_unified_memory.db")
        )
        self._lock = asyncio.Lock()

    @staticmethod
    def _normalize_pg_dsn() -> Optional[str]:
        raw = os.getenv("DATABASE_URL", "").strip()
        if not raw or not raw.startswith(("postgres://", "postgresql://", "postgresql+asyncpg://")):
            return None
        return raw.replace("postgresql+asyncpg://", "postgresql://", 1).replace("postgres://", "postgresql://", 1)

    async def _ensure_postgres(self) -> Any:
        dsn = self._normalize_pg_dsn()
        if not dsn:
            return None
        if self._pg_pool is not None:
            return self._pg_pool

        async with self._lock:
            if self._pg_pool is not None:
                return self._pg_pool
            try:
                import asyncpg  # type: ignore

                pool = await asyncpg.create_pool(dsn=dsn, min_size=1, max_size=5, command_timeout=15)
                async with pool.acquire() as conn:
                    try:
                        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                        await conn.execute(_PG_TABLES_VECTOR)
                        self._pgvector_enabled = True
                    except Exception as vec_exc:
                        logger.info("pgvector unavailable (%s); using Postgres vector JSON", vec_exc)
                        await conn.execute(_PG_TABLES_PLAIN)
                        self._pgvector_enabled = False
                self._pg_pool = pool
                self._pg_initialized = True
                return pool
            except Exception as exc:
                logger.warning("Postgres unified memory unavailable, using SQLite fallback: %s", exc)
                return None

    def _sqlite_connect(self) -> sqlite3.Connection:
        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._sqlite_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.executescript(_SQLITE_DDL)
        return conn

    def storage_status(self) -> Dict[str, Any]:
        has_pg = bool(self._normalize_pg_dsn())
        if has_pg and self._pg_initialized:
            backend = "postgres_pgvector" if self._pgvector_enabled else "postgres_vector_json"
        elif has_pg:
            backend = "postgres_configured"
        else:
            backend = "sqlite_fallback"
        return {
            "backend": backend,
            "pgvector_active": self._pgvector_enabled,
            "persistent": True,
            "embedding_dim": EMBEDDING_DIM,
        }

    async def get_consent(self, user_id: str = "default") -> bool:
        uid = (user_id or "default").strip() or "default"
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT memory_enabled FROM lumo_memory_settings WHERE user_id = $1", uid
                )
                return bool(row["memory_enabled"]) if row is not None else True

        def _read() -> bool:
            with self._sqlite_connect() as conn:
                row = conn.execute(
                    "SELECT memory_enabled FROM lumo_memory_settings WHERE user_id = ?", (uid,)
                ).fetchone()
                return bool(row["memory_enabled"]) if row is not None else True

        return await asyncio.to_thread(_read)

    async def set_consent(self, user_id: str, enabled: bool) -> bool:
        uid = (user_id or "default").strip() or "default"
        now_iso = datetime.now(timezone.utc).isoformat()
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO lumo_memory_settings (user_id, memory_enabled, updated_at)
                    VALUES ($1, $2, NOW())
                    ON CONFLICT (user_id) DO UPDATE SET
                        memory_enabled = EXCLUDED.memory_enabled,
                        updated_at = NOW()
                    """,
                    uid,
                    bool(enabled),
                )
            return bool(enabled)

        def _write() -> None:
            with self._sqlite_connect() as conn:
                conn.execute(
                    """
                    INSERT INTO lumo_memory_settings (user_id, memory_enabled, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT (user_id) DO UPDATE SET
                        memory_enabled = excluded.memory_enabled,
                        updated_at = excluded.updated_at
                    """,
                    (uid, 1 if enabled else 0, now_iso),
                )
                conn.commit()

        await asyncio.to_thread(_write)
        return bool(enabled)

    async def save_memory(
        self,
        *,
        content: str,
        user_id: str = "default",
        category: Optional[str] = None,
        pinned: bool = False,
        source_conversation_id: Optional[str] = None,
        enforce_consent: bool = True,
    ) -> Dict[str, Any]:
        uid = (user_id or "default").strip() or "default"
        clean = re.sub(r"\s+", " ", (content or "").strip())[:500]
        if len(clean) < 3:
            return {"saved": False, "rejected_reason": "TOO_SHORT"}

        if enforce_consent and not await self.get_consent(uid):
            return {"saved": False, "rejected_reason": "CONSENT_DISABLED"}

        blocked, reason = contains_forbidden_pii_or_secret(clean)
        if blocked:
            return {
                "saved": False,
                "rejected_reason": "PII_OR_SECRET_BLOCKED",
                "detail": f"Blocked from pgvector memory ({reason}). Ephemeral vault only.",
            }

        cat = (category or classify_memory_category(clean)).strip().lower()
        vec = compute_bilingual_embedding(clean)
        vec_json = json.dumps(vec)
        now_iso = datetime.now(timezone.utc).isoformat()

        existing = await self.list_memories(user_id=uid, limit=80)
        for item in existing:
            if item.content.lower() == clean.lower():
                if pinned and not item.pinned:
                    await self.set_pinned(item.memory_id, True, user_id=uid)
                    item.pinned = True
                return {"saved": True, "deduplicated": True, "memory": item.to_dict()}

        memory_id = f"mem-{uuid.uuid4().hex[:12]}"
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                if self._pgvector_enabled:
                    await conn.execute(
                        """
                        INSERT INTO lumo_unified_memories (
                            memory_id, user_id, category, content, pinned,
                            source_conversation_id, embedding, embedding_json,
                            created_at, updated_at, last_used_at
                        )
                        VALUES ($1,$2,$3,$4,$5,$6,$7::vector,$8,NOW(),NOW(),NOW())
                        """,
                        memory_id, uid, cat, clean, bool(pinned),
                        source_conversation_id, _vector_to_pg_literal(vec), vec_json,
                    )
                else:
                    await conn.execute(
                        """
                        INSERT INTO lumo_unified_memories (
                            memory_id, user_id, category, content, pinned,
                            source_conversation_id, embedding_json,
                            created_at, updated_at, last_used_at
                        )
                        VALUES ($1,$2,$3,$4,$5,$6,$7,NOW(),NOW(),NOW())
                        """,
                        memory_id, uid, cat, clean, bool(pinned),
                        source_conversation_id, vec_json,
                    )
        else:
            def _insert() -> None:
                with self._sqlite_connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO lumo_unified_memories (
                            memory_id, user_id, category, content, pinned,
                            source_conversation_id, embedding_json,
                            created_at, updated_at, last_used_at
                        )
                        VALUES (?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            memory_id, uid, cat, clean, 1 if pinned else 0,
                            source_conversation_id, vec_json, now_iso, now_iso, now_iso,
                        ),
                    )
                    conn.commit()

            await asyncio.to_thread(_insert)

        rec = MemoryRecord(
            memory_id=memory_id, user_id=uid, category=cat, content=clean,
            pinned=bool(pinned), source_conversation_id=source_conversation_id,
            score=1.0, created_at=now_iso, updated_at=now_iso,
        )
        return {"saved": True, "deduplicated": False, "memory": rec.to_dict()}

    async def list_memories(self, user_id: str = "default", limit: int = 80) -> List[MemoryRecord]:
        uid = (user_id or "default").strip() or "default"
        pool = await self._ensure_postgres()
        rows: List[Dict[str, Any]] = []
        if pool is not None:
            async with pool.acquire() as conn:
                recs = await conn.fetch(
                    """
                    SELECT memory_id, user_id, category, content, pinned,
                           source_conversation_id, created_at, updated_at
                    FROM lumo_unified_memories
                    WHERE user_id = $1
                    ORDER BY pinned DESC, updated_at DESC
                    LIMIT $2
                    """,
                    uid, limit,
                )
                rows = [dict(r) for r in recs]
        else:
            def _read() -> List[Dict[str, Any]]:
                with self._sqlite_connect() as conn:
                    cur = conn.execute(
                        """
                        SELECT memory_id, user_id, category, content, pinned,
                               source_conversation_id, created_at, updated_at
                        FROM lumo_unified_memories
                        WHERE user_id = ?
                        ORDER BY pinned DESC, updated_at DESC
                        LIMIT ?
                        """,
                        (uid, limit),
                    )
                    return [dict(r) for r in cur.fetchall()]

            rows = await asyncio.to_thread(_read)

        return [
            MemoryRecord(
                memory_id=str(r["memory_id"]),
                user_id=str(r["user_id"]),
                category=str(r["category"]),
                content=str(r["content"]),
                pinned=bool(r["pinned"]),
                source_conversation_id=r.get("source_conversation_id"),
                score=1.0 if r["pinned"] else 0.5,
                created_at=r["created_at"].isoformat() if hasattr(r["created_at"], "isoformat") else str(r["created_at"]),
                updated_at=r["updated_at"].isoformat() if hasattr(r["updated_at"], "isoformat") else str(r["updated_at"]),
            )
            for r in rows
        ]

    async def set_pinned(self, memory_id: str, pinned: bool, user_id: str = "default") -> bool:
        uid = (user_id or "default").strip() or "default"
        now_iso = datetime.now(timezone.utc).isoformat()
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                res = await conn.execute(
                    "UPDATE lumo_unified_memories SET pinned = $1, updated_at = NOW() WHERE memory_id = $2 AND user_id = $3",
                    bool(pinned), memory_id, uid,
                )
                return not res.endswith(" 0")

        def _upd() -> bool:
            with self._sqlite_connect() as conn:
                cur = conn.execute(
                    "UPDATE lumo_unified_memories SET pinned = ?, updated_at = ? WHERE memory_id = ? AND user_id = ?",
                    (1 if pinned else 0, now_iso, memory_id, uid),
                )
                conn.commit()
                return cur.rowcount > 0

        return await asyncio.to_thread(_upd)

    async def delete_memory(self, memory_id: str, user_id: str = "default") -> bool:
        uid = (user_id or "default").strip() or "default"
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                res = await conn.execute(
                    "DELETE FROM lumo_unified_memories WHERE memory_id = $1 AND user_id = $2",
                    memory_id, uid,
                )
                return not res.endswith(" 0")

        def _del() -> bool:
            with self._sqlite_connect() as conn:
                cur = conn.execute(
                    "DELETE FROM lumo_unified_memories WHERE memory_id = ? AND user_id = ?",
                    (memory_id, uid),
                )
                conn.commit()
                return cur.rowcount > 0

        return await asyncio.to_thread(_del)

    async def recall_memories(
        self,
        *,
        query: str,
        user_id: str = "default",
        limit: int = 5,
        min_score: float = 0.16,
    ) -> List[MemoryRecord]:
        uid = (user_id or "default").strip() or "default"
        if not await self.get_consent(uid):
            return []

        q_vec = compute_bilingual_embedding(query)
        q_tokens = {w for w in re.findall(r"[a-z0-9\u0900-\u097f]{3,}", (query or "").lower()) if w not in _STOP_WORDS}
        pool = await self._ensure_postgres()
        scored: List[MemoryRecord] = []

        if pool is not None and self._pgvector_enabled:
            async with pool.acquire() as conn:
                recs = await conn.fetch(
                    """
                    SELECT memory_id, user_id, category, content, pinned,
                           source_conversation_id, created_at, updated_at,
                           (1.0 - (embedding <=> $2::vector)) AS sim
                    FROM lumo_unified_memories
                    WHERE user_id = $1
                    ORDER BY pinned DESC, sim DESC, updated_at DESC
                    LIMIT 40
                    """,
                    uid, _vector_to_pg_literal(q_vec),
                )
                for r in recs:
                    sim = float(r["sim"] or 0.0)
                    c_tokens = set(re.findall(r"[a-z0-9\u0900-\u097f]{3,}", str(r["content"]).lower()))
                    lex = len(q_tokens & c_tokens) / max(1, min(len(q_tokens), 6)) if q_tokens else 0.0
                    total = sim * 0.72 + lex * 0.28 + (0.25 if r["pinned"] else 0.0)
                    if r["pinned"] or total >= min_score:
                        scored.append(
                            MemoryRecord(
                                memory_id=str(r["memory_id"]), user_id=str(r["user_id"]),
                                category=str(r["category"]), content=str(r["content"]),
                                pinned=bool(r["pinned"]), source_conversation_id=r.get("source_conversation_id"),
                                score=total, created_at=r["created_at"].isoformat(), updated_at=r["updated_at"].isoformat(),
                            )
                        )
        else:
            raw_rows: List[Dict[str, Any]] = []
            if pool is not None:
                async with pool.acquire() as conn:
                    recs = await conn.fetch(
                        """
                        SELECT memory_id, user_id, category, content, pinned,
                               source_conversation_id, embedding_json, created_at, updated_at
                        FROM lumo_unified_memories
                        WHERE user_id = $1
                        ORDER BY pinned DESC, updated_at DESC
                        LIMIT 150
                        """,
                        uid,
                    )
                    raw_rows = [dict(r) for r in recs]
            else:
                def _read_all() -> List[Dict[str, Any]]:
                    with self._sqlite_connect() as conn:
                        cur = conn.execute(
                            """
                            SELECT memory_id, user_id, category, content, pinned,
                                   source_conversation_id, embedding_json, created_at, updated_at
                            FROM lumo_unified_memories
                            WHERE user_id = ?
                            ORDER BY pinned DESC, updated_at DESC
                            LIMIT 150
                            """,
                            (uid,),
                        )
                        return [dict(r) for r in cur.fetchall()]

                raw_rows = await asyncio.to_thread(_read_all)

            for r in raw_rows:
                try:
                    emb = json.loads(r.get("embedding_json") or "[]")
                except Exception:
                    emb = []
                sim = cosine_similarity(q_vec, emb) if isinstance(emb, list) else 0.0
                c_tokens = set(re.findall(r"[a-z0-9\u0900-\u097f]{3,}", str(r["content"]).lower()))
                lex = len(q_tokens & c_tokens) / max(1, min(len(q_tokens), 6)) if q_tokens else 0.0
                pinned = bool(r["pinned"])
                total = sim * 0.72 + lex * 0.28 + (0.25 if pinned else 0.0)
                if pinned or total >= min_score:
                    cr, up = r["created_at"], r["updated_at"]
                    scored.append(
                        MemoryRecord(
                            memory_id=str(r["memory_id"]), user_id=str(r["user_id"]),
                            category=str(r["category"]), content=str(r["content"]),
                            pinned=pinned, source_conversation_id=r.get("source_conversation_id"),
                            score=total,
                            created_at=cr.isoformat() if hasattr(cr, "isoformat") else str(cr),
                            updated_at=up.isoformat() if hasattr(up, "isoformat") else str(up),
                        )
                    )

        scored.sort(key=lambda m: (m.pinned, m.score), reverse=True)
        return scored[:limit]

    async def forget_by_command(self, prompt: str, user_id: str = "default") -> Tuple[bool, List[Dict[str, Any]]]:
        uid = (user_id or "default").strip() or "default"
        clean = (prompt or "").strip()
        if not clean:
            return False, []

        if _RE_FORGET_RECENT.match(clean):
            all_mems = await self.list_memories(user_id=uid, limit=25)
            if not all_mems:
                return True, []
            all_mems.sort(key=lambda m: m.updated_at, reverse=True)
            target = all_mems[0]
            if await self.delete_memory(target.memory_id, user_id=uid):
                return True, [target.to_dict()]
            return True, []

        topic: Optional[str] = None
        m_pre = _RE_FORGET_TOPIC_PREFIX.search(clean)
        if m_pre:
            topic = m_pre.group(1).strip(" .!?\"'")
        else:
            m_suf = _RE_FORGET_TOPIC_SUFFIX.match(clean)
            if m_suf:
                topic = m_suf.group(1).strip(" .!?\"'")

        if not topic or len(topic) < 2:
            return False, []

        all_mems = await self.list_memories(user_id=uid, limit=100)
        t_vec = compute_bilingual_embedding(topic)
        t_tokens = {w for w in re.findall(r"[a-z0-9\u0900-\u097f]{2,}", topic.lower()) if w not in _STOP_WORDS}

        deleted: List[Dict[str, Any]] = []
        for mem in all_mems:
            m_tokens = set(re.findall(r"[a-z0-9\u0900-\u097f]{2,}", mem.content.lower()))
            overlap = len(t_tokens & m_tokens) / max(1, len(t_tokens)) if t_tokens else 0.0
            sim = cosine_similarity(t_vec, compute_bilingual_embedding(mem.content))
            if topic.lower() in mem.content.lower() or overlap >= 0.45 or sim >= 0.42:
                if await self.delete_memory(mem.memory_id, user_id=uid):
                    deleted.append(mem.to_dict())
                    if len(deleted) >= 5:
                        break
        return True, deleted

    async def handle_turn_memory(
        self,
        *,
        prompt: str,
        user_id: str = "default",
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        uid = (user_id or "default").strip() or "default"
        clean = (prompt or "").strip()
        consent_on = await self.get_consent(uid)

        forgotten: List[Dict[str, Any]] = []
        saved: List[Dict[str, Any]] = []
        rejected_pii = False

        is_forget, deleted_items = await self.forget_by_command(clean, user_id=uid)
        if is_forget:
            forgotten = deleted_items
        elif consent_on and clean:
            m_rem = _RE_EXPLICIT_REMEMBER.match(clean)
            if m_rem:
                fact = m_rem.group(1).strip()
                is_pin = bool(re.match(r"(?i)^\s*(?:hamesha|pin)\b", clean))
                res = await self.save_memory(
                    content=fact, user_id=uid, pinned=is_pin,
                    source_conversation_id=conversation_id, enforce_consent=True,
                )
                if res.get("saved") and res.get("memory"):
                    saved.append(res["memory"])
                elif res.get("rejected_reason") == "PII_OR_SECRET_BLOCKED":
                    rejected_pii = True
            else:
                for cat, pat, auto_pin in _AUTO_EXTRACT_RULES:
                    match = pat.search(clean)
                    if match:
                        snippet = match.group(0).strip()
                        res = await self.save_memory(
                            content=snippet, user_id=uid, category=cat, pinned=auto_pin,
                            source_conversation_id=conversation_id, enforce_consent=True,
                        )
                        if res.get("saved") and res.get("memory") and not res.get("deduplicated"):
                            saved.append(res["memory"])
                        elif res.get("rejected_reason") == "PII_OR_SECRET_BLOCKED":
                            rejected_pii = True
                        break

        recalled = await self.recall_memories(query=clean, user_id=uid, limit=5) if consent_on else []
        return {
            "memory_enabled": consent_on,
            "count": len(recalled),
            "memories_used": len(recalled),
            "memories": [m.to_dict() for m in recalled],
            "saved_memories": saved,
            "forgotten_memories": forgotten,
            "forget_command_detected": is_forget,
            "rejected_pii": rejected_pii,
            "storage": self.storage_status(),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


unified_memory_store = UnifiedPgVectorMemoryStore()
