from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

logger = logging.getLogger("lumo.ai.stream_persistence")

SSE_HEARTBEAT_INTERVAL_SECONDS = 10.0
PART_SEAM_MARKER_PREFIX = "<!--LUMO_PART_SEAM:"
CODE_FENCE_RE = re.compile(r"(?m)^\s*```")


def format_sse_event(event_name: str, payload: Dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def count_code_fences(text: str) -> int:
    return len(CODE_FENCE_RE.findall(text or ""))


def analyze_stream_completeness(
    text: str,
    finish_reason: Optional[str],
    min_target_chars: int = 0,
) -> Tuple[bool, str]:
    """
    Determines whether an answer is genuinely complete or needs seamless continuation.
    Checks unclosed Markdown code fences, provider token cutoffs, and length targets.
    """
    cleaned = (text or "").rstrip()
    if not cleaned:
        return True, "empty"

    if count_code_fences(cleaned) % 2 == 1:
        return False, "unclosed_code_fence"

    fr = (finish_reason or "").strip().lower()
    if fr in ("length", "max_tokens", "token_limit"):
        return False, "provider_token_limit"

    if min_target_chars > 0 and len(cleaned) < int(min_target_chars * 0.85):
        return False, "below_length_target"

    # Mid-sentence cutoff heuristic when finish reason wasn't an explicit clean stop
    if fr not in ("stop", "end_turn", "complete") and len(cleaned) >= 400:
        if cleaned[-1] not in ".!?।\"'`)]}*":
            return False, "mid_sentence_cutoff"

    return True, "complete"


def extract_continuation_anchor(text: str, max_chars: int = 260) -> str:
    """Returns exact tail anchor so the next continuation wave resumes without repeating."""
    cleaned = (text or "").rstrip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[-max_chars:]


async def sse_stream_with_heartbeat(
    source: AsyncGenerator[str, None],
    heartbeat_seconds: float = SSE_HEARTBEAT_INTERVAL_SECONDS,
) -> AsyncGenerator[str, None]:
    """
    Wraps any SSE text generator with a 10s keepalive comment stream so Vercel/Render
    reverse proxies never kill long-running research, code, or story streams past 60s.
    """
    queue: asyncio.Queue[Optional[Tuple[str, Any]]] = asyncio.Queue(maxsize=128)

    async def _pump() -> None:
        try:
            async for chunk in source:
                await queue.put(("chunk", chunk))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await queue.put(("error", exc))
        finally:
            await queue.put(None)

    pump_task = asyncio.create_task(_pump())
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
            except asyncio.TimeoutError:
                yield ": lumo-heartbeat\n\n"
                continue

            if item is None:
                break
            kind, value = item
            if kind == "error":
                raise value
            yield value
    finally:
        if not pump_task.done():
            pump_task.cancel()
            try:
                await pump_task
            except (asyncio.CancelledError, Exception):
                pass


@dataclass
class MessageLedgerEntry:
    message_id: str
    conversation_id: str
    role: str
    content: str
    status: str  # streaming | partial | complete | aborted
    model_id: str
    finish_reason: str
    continuation_count: int
    routing_reason: Optional[str]
    firewall_summary: Dict[str, Any]
    sources: List[Dict[str, Any]]
    updated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "message_id": self.message_id,
            "conversation_id": self.conversation_id,
            "role": self.role,
            "content": self.content,
            "status": self.status,
            "model_id": self.model_id,
            "finish_reason": self.finish_reason,
            "continuation_count": self.continuation_count,
            "routing_reason": self.routing_reason,
            "firewall_summary": self.firewall_summary,
            "sources": self.sources,
            "updated_at": self.updated_at,
        }


_PG_DDL = """
CREATE TABLE IF NOT EXISTS lumo_chat_ledger (
    message_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'assistant',
    content TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'streaming',
    model_id TEXT NOT NULL DEFAULT '',
    finish_reason TEXT NOT NULL DEFAULT '',
    continuation_count INTEGER NOT NULL DEFAULT 0,
    routing_reason TEXT,
    firewall_summary_json TEXT NOT NULL DEFAULT '{}',
    sources_json TEXT NOT NULL DEFAULT '[]',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_lumo_chat_ledger_conv
    ON lumo_chat_ledger (conversation_id, updated_at DESC);
"""

_SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS lumo_chat_ledger (
    message_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'assistant',
    content TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'streaming',
    model_id TEXT NOT NULL DEFAULT '',
    finish_reason TEXT NOT NULL DEFAULT '',
    continuation_count INTEGER NOT NULL DEFAULT 0,
    routing_reason TEXT,
    firewall_summary_json TEXT NOT NULL DEFAULT '{}',
    sources_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lumo_chat_ledger_conv
    ON lumo_chat_ledger (conversation_id, updated_at DESC);
"""


class StreamCheckpointStore:
    """
    Persistent partial-answer & trust-metadata ledger.
    Uses Postgres (`DATABASE_URL` via asyncpg) in production and falls back cleanly
    to local SQLite in dev/test when Postgres is not configured.
    """

    def __init__(self) -> None:
        self._pg_pool: Any = None
        self._pg_initialized = False
        self._sqlite_path = Path(os.getenv("LUMO_LEDGER_SQLITE_PATH", "/tmp/lumo_chat_ledger.db"))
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
                    await conn.execute(_PG_DDL)
                self._pg_pool = pool
                self._pg_initialized = True
                return pool
            except Exception as exc:
                logger.warning("Postgres ledger unavailable, using SQLite fallback: %s", exc)
                return None

    def _sqlite_connect(self) -> sqlite3.Connection:
        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._sqlite_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.executescript(_SQLITE_DDL)
        return conn

    def storage_status(self) -> Dict[str, Any]:
        has_pg = bool(self._normalize_pg_dsn())
        return {
            "backend": "postgres" if (has_pg and self._pg_initialized) else ("postgres_configured" if has_pg else "sqlite_fallback"),
            "persistent": True,
        }

    async def upsert_checkpoint(
        self,
        *,
        message_id: str,
        conversation_id: str,
        content: str,
        status: str = "streaming",
        role: str = "assistant",
        model_id: str = "",
        finish_reason: str = "",
        continuation_count: int = 0,
        routing_reason: Optional[str] = None,
        firewall_summary: Optional[Dict[str, Any]] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
    ) -> MessageLedgerEntry:
        now_iso = datetime.now(timezone.utc).isoformat()
        fw_json = json.dumps(firewall_summary or {}, ensure_ascii=False)
        src_json = json.dumps(sources or [], ensure_ascii=False)

        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO lumo_chat_ledger (
                        message_id, conversation_id, role, content, status,
                        model_id, finish_reason, continuation_count, routing_reason,
                        firewall_summary_json, sources_json, updated_at
                    )
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,NOW())
                    ON CONFLICT (message_id) DO UPDATE SET
                        content = EXCLUDED.content,
                        status = EXCLUDED.status,
                        model_id = EXCLUDED.model_id,
                        finish_reason = EXCLUDED.finish_reason,
                        continuation_count = EXCLUDED.continuation_count,
                        routing_reason = COALESCE(EXCLUDED.routing_reason, lumo_chat_ledger.routing_reason),
                        firewall_summary_json = EXCLUDED.firewall_summary_json,
                        sources_json = EXCLUDED.sources_json,
                        updated_at = NOW()
                    """,
                    message_id,
                    conversation_id,
                    role,
                    content,
                    status,
                    model_id,
                    finish_reason,
                    int(continuation_count),
                    routing_reason,
                    fw_json,
                    src_json,
                )
        else:
            def _write_sqlite() -> None:
                with self._sqlite_connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO lumo_chat_ledger (
                            message_id, conversation_id, role, content, status,
                            model_id, finish_reason, continuation_count, routing_reason,
                            firewall_summary_json, sources_json, updated_at
                        )
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                        ON CONFLICT (message_id) DO UPDATE SET
                            content = excluded.content,
                            status = excluded.status,
                            model_id = excluded.model_id,
                            finish_reason = excluded.finish_reason,
                            continuation_count = excluded.continuation_count,
                            routing_reason = COALESCE(excluded.routing_reason, lumo_chat_ledger.routing_reason),
                            firewall_summary_json = excluded.firewall_summary_json,
                            sources_json = excluded.sources_json,
                            updated_at = excluded.updated_at
                        """,
                        (
                            message_id,
                            conversation_id,
                            role,
                            content,
                            status,
                            model_id,
                            finish_reason,
                            int(continuation_count),
                            routing_reason,
                            fw_json,
                            src_json,
                            now_iso,
                        ),
                    )
                    conn.commit()

            await asyncio.to_thread(_write_sqlite)

        return MessageLedgerEntry(
            message_id=message_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            status=status,
            model_id=model_id,
            finish_reason=finish_reason,
            continuation_count=int(continuation_count),
            routing_reason=routing_reason,
            firewall_summary=firewall_summary or {},
            sources=sources or [],
            updated_at=now_iso,
        )

    async def list_conversation(self, conversation_id: str, limit: int = 80) -> List[MessageLedgerEntry]:
        pool = await self._ensure_postgres()
        rows: List[Dict[str, Any]] = []
        if pool is not None:
            async with pool.acquire() as conn:
                recs = await conn.fetch(
                    """
                    SELECT message_id, conversation_id, role, content, status,
                           model_id, finish_reason, continuation_count, routing_reason,
                           firewall_summary_json, sources_json, updated_at
                    FROM lumo_chat_ledger
                    WHERE conversation_id = $1
                    ORDER BY updated_at ASC
                    LIMIT $2
                    """,
                    conversation_id,
                    limit,
                )
                rows = [dict(r) for r in recs]
        else:
            def _read_sqlite() -> List[Dict[str, Any]]:
                with self._sqlite_connect() as conn:
                    cur = conn.execute(
                        """
                        SELECT message_id, conversation_id, role, content, status,
                               model_id, finish_reason, continuation_count, routing_reason,
                               firewall_summary_json, sources_json, updated_at
                        FROM lumo_chat_ledger
                        WHERE conversation_id = ?
                        ORDER BY updated_at ASC
                        LIMIT ?
                        """,
                        (conversation_id, limit),
                    )
                    return [dict(r) for r in cur.fetchall()]

            rows = await asyncio.to_thread(_read_sqlite)

        entries: List[MessageLedgerEntry] = []
        for r in rows:
            upd = r.get("updated_at")
            upd_str = upd.isoformat() if hasattr(upd, "isoformat") else str(upd or "")
            entries.append(
                MessageLedgerEntry(
                    message_id=str(r["message_id"]),
                    conversation_id=str(r["conversation_id"]),
                    role=str(r.get("role") or "assistant"),
                    content=str(r.get("content") or ""),
                    status=str(r.get("status") or "complete"),
                    model_id=str(r.get("model_id") or ""),
                    finish_reason=str(r.get("finish_reason") or ""),
                    continuation_count=int(r.get("continuation_count") or 0),
                    routing_reason=r.get("routing_reason"),
                    firewall_summary=json.loads(r.get("firewall_summary_json") or "{}"),
                    sources=json.loads(r.get("sources_json") or "[]"),
                    updated_at=upd_str,
                )
            )
        return entries


stream_checkpoint_store = StreamCheckpointStore()
