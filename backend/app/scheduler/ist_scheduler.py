from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple
import uuid

from app.ai.milestone2_agent import extract_public_urls, web_search
from app.ai.stream_persistence import stream_checkpoint_store
from app.connectors.registry import execute_connector_action

logger = logging.getLogger("lumo.scheduler.ist")

IST_OFFSET = timezone(timedelta(hours=5, minutes=30), name="IST")

# Natural Hinglish & English daily schedule patterns
_RE_SCHEDULE_TRIGGER = re.compile(
    r"(?i)\b(?:har\s+(?:subah|shaam|raat|din|roz)|roz(?:ana)?|every\s+(?:day|morning|evening|night)|daily|schedule\s+(?:a\s+)?(?:daily|brief|task))\b"
)
_RE_BAJE_TIME = re.compile(
    r"(?i)\b(?:(subah|morning|dopahar|afternoon|shaam|evening|raat|night)\s+)?"
    r"(\d{1,2})(?::(\d{2}))?\s*(?:baje|am|pm)\b(?:\s*(am|pm))?"
)
_RE_AT_TIME = re.compile(
    r"(?i)\bat\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b"
)


def now_ist() -> datetime:
    return datetime.now(IST_OFFSET)


def parse_ist_schedule(prompt: str) -> Optional[Tuple[int, int, str]]:
    """
    Parses Hinglish/English daily schedule phrases like:
      - 'Har subah 9 baje IST yeh brief' -> (9, 0, '09:00 IST')
      - 'Roz shaam 8:30 baje news summary' -> (20, 30, '20:30 IST')
      - 'Every day at 7 AM IST AI updates' -> (7, 0, '07:00 IST')
    Returns (hour_24, minute, label) or None if no schedule intent is found.
    """
    text = (prompt or "").strip()
    if not text or not _RE_SCHEDULE_TRIGGER.search(text):
        return None

    low = text.lower()
    hour = 9
    minute = 0

    m = _RE_BAJE_TIME.search(text)
    if m:
        period = (m.group(1) or "").lower()
        hour = int(m.group(2))
        minute = int(m.group(3) or 0)
        ampm = (m.group(4) or "").lower()
        if not ampm:
            raw_span = m.group(0).lower()
            if "pm" in raw_span:
                ampm = "pm"
            elif "am" in raw_span:
                ampm = "am"

        if ampm == "pm" and 1 <= hour <= 11:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        elif period in ("shaam", "evening", "raat", "night", "dopahar", "afternoon") and 1 <= hour <= 11:
            hour += 12
        elif period in ("subah", "morning") and hour == 12:
            hour = 0
    else:
        m2 = _RE_AT_TIME.search(text)
        if m2:
            hour = int(m2.group(1))
            minute = int(m2.group(2) or 0)
            ampm = (m2.group(3) or "").lower()
            if ampm == "pm" and 1 <= hour <= 11:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
        elif any(k in low for k in ("shaam", "evening")):
            hour, minute = 19, 0
        elif any(k in low for k in ("raat", "night")):
            hour, minute = 21, 0

    hour = max(0, min(23, hour))
    minute = max(0, min(59, minute))
    return hour, minute, f"{hour:02d}:{minute:02d} IST"


def compute_next_run_utc(hour_ist: int, minute_ist: int, ref_utc: Optional[datetime] = None) -> datetime:
    """Computes next upcoming UTC timestamp matching HH:MM in Asia/Kolkata (IST)."""
    base_utc = ref_utc or datetime.now(timezone.utc)
    base_ist = base_utc.astimezone(IST_OFFSET)
    candidate_ist = base_ist.replace(hour=hour_ist, minute=minute_ist, second=0, microsecond=0)
    if candidate_ist <= base_ist:
        candidate_ist += timedelta(days=1)
    return candidate_ist.astimezone(timezone.utc)


def format_ist_display(utc_iso: str) -> str:
    try:
        dt = datetime.fromisoformat(utc_iso.replace("Z", "+00:00")).astimezone(IST_OFFSET)
        return dt.strftime("%d %b %Y, %I:%M %p IST")
    except Exception:
        return utc_iso


_PG_DDL = """
CREATE TABLE IF NOT EXISTS lumo_scheduled_tasks (
    task_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    conversation_id TEXT NOT NULL,
    title TEXT NOT NULL,
    prompt TEXT NOT NULL,
    hour_ist INTEGER NOT NULL DEFAULT 9,
    minute_ist INTEGER NOT NULL DEFAULT 0,
    webhook_url TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    next_run_at_utc TIMESTAMPTZ NOT NULL,
    last_run_at_utc TIMESTAMPTZ,
    run_count INTEGER NOT NULL DEFAULT 0,
    last_summary TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_lumo_sched_due
    ON lumo_scheduled_tasks (status, next_run_at_utc ASC);
"""

_SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS lumo_scheduled_tasks (
    task_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    conversation_id TEXT NOT NULL,
    title TEXT NOT NULL,
    prompt TEXT NOT NULL,
    hour_ist INTEGER NOT NULL DEFAULT 9,
    minute_ist INTEGER NOT NULL DEFAULT 0,
    webhook_url TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    next_run_at_utc TEXT NOT NULL,
    last_run_at_utc TEXT,
    run_count INTEGER NOT NULL DEFAULT 0,
    last_summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lumo_sched_due
    ON lumo_scheduled_tasks (status, next_run_at_utc ASC);
"""


class PersistentISTScheduler:
    """
    Postgres-backed IST daily scheduler (SQLite fallback only when DATABASE_URL is unset).
    Survives Render restarts and appends brief outputs straight into the chat ledger.
    """

    def __init__(self) -> None:
        self._pg_pool: Any = None
        self._pg_initialized = False
        self._sqlite_path = Path(
            os.getenv("LUMO_SCHEDULER_SQLITE_PATH", "/tmp/lumo_ist_scheduler.db")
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
                    await conn.execute(_PG_DDL)
                self._pg_pool = pool
                self._pg_initialized = True
                return pool
            except Exception as exc:
                logger.warning("Postgres scheduler unavailable, using SQLite fallback: %s", exc)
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
            "timezone": "Asia/Kolkata (IST)",
            "persistent": True,
            "tick_secret_configured": bool(os.getenv("SCHEDULER_TICK_SECRET", "").strip()),
        }

    @staticmethod
    def _decode_row(r: Dict[str, Any]) -> Dict[str, Any]:
        nr = r["next_run_at_utc"]
        lr = r.get("last_run_at_utc")
        nr_iso = nr.isoformat() if hasattr(nr, "isoformat") else str(nr)
        lr_iso = lr.isoformat() if hasattr(lr, "isoformat") else (str(lr) if lr else None)
        h = int(r.get("hour_ist") or 9)
        m = int(r.get("minute_ist") or 0)
        return {
            "task_id": str(r["task_id"]),
            "user_id": str(r["user_id"]),
            "conversation_id": str(r["conversation_id"]),
            "title": str(r["title"]),
            "prompt": str(r["prompt"]),
            "hour_ist": h,
            "minute_ist": m,
            "schedule_ist_label": f"Daily at {h:02d}:{m:02d} IST",
            "webhook_url": r.get("webhook_url"),
            "status": str(r["status"]),
            "next_run_at_utc": nr_iso,
            "next_run_ist": format_ist_display(nr_iso),
            "last_run_at_utc": lr_iso,
            "last_run_ist": format_ist_display(lr_iso) if lr_iso else None,
            "run_count": int(r.get("run_count") or 0),
            "last_summary": str(r.get("last_summary") or ""),
        }

    async def create_task(
        self,
        *,
        user_id: str,
        conversation_id: str,
        prompt: str,
        hour_ist: int = 9,
        minute_ist: int = 0,
        title: Optional[str] = None,
        webhook_url: Optional[str] = None,
        next_run_override_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        tid = f"sched-{uuid.uuid4().hex[:12]}"
        uid = (user_id or "default").strip() or "default"
        h = max(0, min(23, int(hour_ist)))
        m = max(0, min(59, int(minute_ist)))
        clean_prompt = (prompt or "").strip()[:1000]
        clean_title = (title or clean_prompt[:72] or "Daily IST Brief").strip()
        next_utc = next_run_override_utc or compute_next_run_utc(h, m)
        now_iso = datetime.now(timezone.utc).isoformat()
        next_iso = next_utc.isoformat()

        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO lumo_scheduled_tasks (
                        task_id, user_id, conversation_id, title, prompt,
                        hour_ist, minute_ist, webhook_url, status,
                        next_run_at_utc, run_count, last_summary, created_at, updated_at
                    )
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,'active',$9,0,'',NOW(),NOW())
                    """,
                    tid, uid, conversation_id, clean_title, clean_prompt, h, m, webhook_url, next_utc,
                )
        else:
            def _ins() -> None:
                with self._sqlite_connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO lumo_scheduled_tasks (
                            task_id, user_id, conversation_id, title, prompt,
                            hour_ist, minute_ist, webhook_url, status,
                            next_run_at_utc, run_count, last_summary, created_at, updated_at
                        )
                        VALUES (?,?,?,?,?,?,?,?,'active',?,0,'',?,?)
                        """,
                        (tid, uid, conversation_id, clean_title, clean_prompt, h, m, webhook_url, next_iso, now_iso, now_iso),
                    )
                    conn.commit()

            await asyncio.to_thread(_ins)

        return self._decode_row({
            "task_id": tid, "user_id": uid, "conversation_id": conversation_id,
            "title": clean_title, "prompt": clean_prompt, "hour_ist": h, "minute_ist": m,
            "webhook_url": webhook_url, "status": "active", "next_run_at_utc": next_iso,
            "last_run_at_utc": None, "run_count": 0, "last_summary": "",
        })

    async def list_tasks(
        self,
        *,
        user_id: str = "default",
        conversation_id: Optional[str] = None,
        limit: int = 30,
    ) -> List[Dict[str, Any]]:
        uid = (user_id or "default").strip() or "default"
        pool = await self._ensure_postgres()
        rows: List[Dict[str, Any]] = []
        if pool is not None:
            async with pool.acquire() as conn:
                if conversation_id:
                    recs = await conn.fetch(
                        "SELECT * FROM lumo_scheduled_tasks WHERE user_id = $1 AND conversation_id = $2 ORDER BY created_at DESC LIMIT $3",
                        uid, conversation_id, limit,
                    )
                else:
                    recs = await conn.fetch(
                        "SELECT * FROM lumo_scheduled_tasks WHERE user_id = $1 ORDER BY created_at DESC LIMIT $2",
                        uid, limit,
                    )
                rows = [dict(r) for r in recs]
        else:
            def _read() -> List[Dict[str, Any]]:
                with self._sqlite_connect() as conn:
                    if conversation_id:
                        cur = conn.execute(
                            "SELECT * FROM lumo_scheduled_tasks WHERE user_id = ? AND conversation_id = ? ORDER BY created_at DESC LIMIT ?",
                            (uid, conversation_id, limit),
                        )
                    else:
                        cur = conn.execute(
                            "SELECT * FROM lumo_scheduled_tasks WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                            (uid, limit),
                        )
                    return [dict(r) for r in cur.fetchall()]

            rows = await asyncio.to_thread(_read)
        return [self._decode_row(r) for r in rows]

    async def set_status(self, task_id: str, status: str) -> bool:
        now_iso = datetime.now(timezone.utc).isoformat()
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                res = await conn.execute(
                    "UPDATE lumo_scheduled_tasks SET status = $1, updated_at = NOW() WHERE task_id = $2",
                    status, task_id,
                )
                return not res.endswith(" 0")

        def _upd() -> bool:
            with self._sqlite_connect() as conn:
                cur = conn.execute(
                    "UPDATE lumo_scheduled_tasks SET status = ?, updated_at = ? WHERE task_id = ?",
                    (status, now_iso, task_id),
                )
                conn.commit()
                return cur.rowcount > 0

        return await asyncio.to_thread(_upd)

    async def delete_task(self, task_id: str) -> bool:
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                res = await conn.execute("DELETE FROM lumo_scheduled_tasks WHERE task_id = $1", task_id)
                return not res.endswith(" 0")

        def _del() -> bool:
            with self._sqlite_connect() as conn:
                cur = conn.execute("DELETE FROM lumo_scheduled_tasks WHERE task_id = ?", (task_id,))
                conn.commit()
                return cur.rowcount > 0

        return await asyncio.to_thread(_del)

    async def _execute_single_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        run_ist = now_ist().strftime("%d %b %Y, %I:%M %p IST")
        search_res = await web_search(task["prompt"], max_results=4)
        sources = search_res.get("sources") or []

        lines = [f"### ⏰ Scheduled Brief ({run_ist})", f"**Task:** {task['title']}", ""]
        if sources:
            lines.append("**Live Sources Found:**")
            for s in sources:
                lines.append(f"- [{s.get('index', 1)}] **{s.get('title', 'Source')}** ({s.get('domain', '')}): {s.get('snippet', '')}")
        else:
            lines.append(
                f"_{search_res.get('detail') or 'Web search is offline (SEARXNG_URL not configured); scheduled reminder recorded honestly.'}_"
            )
        brief_md = "\n".join(lines)

        # Append scheduled brief directly to the chat ledger so it appears inside that chat
        msg_id = f"sched-msg-{uuid.uuid4().hex[:10]}"
        await stream_checkpoint_store.upsert_checkpoint(
            message_id=msg_id,
            conversation_id=task["conversation_id"],
            role="assistant",
            content=brief_md,
            status="complete",
            model_id="lumo-ist-scheduler",
            finish_reason="scheduled_run",
            sources=[{k: v for k, v in s.items() if k != "text"} for s in sources],
        )

        # Optional outbound SSRF-guarded HTTPS webhook delivery
        webhook_res = None
        if task.get("webhook_url"):
            webhook_res = await execute_connector_action(
                user_id=task["user_id"],
                connector_id="webhooks",
                action_name="post_webhook",
                payload={"url": task["webhook_url"], "body": {"task_id": task["task_id"], "brief": brief_md, "run_ist": run_ist}},
                confirmed=True,
            )

        # Advance next_run_at_utc to next IST occurrence
        now_utc = datetime.now(timezone.utc)
        next_utc = compute_next_run_utc(task["hour_ist"], task["minute_ist"], ref_utc=now_utc + timedelta(seconds=61))
        summary = f"Ran at {run_ist} ({len(sources)} sources)"

        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE lumo_scheduled_tasks
                    SET next_run_at_utc = $1, last_run_at_utc = NOW(),
                        run_count = run_count + 1, last_summary = $2, updated_at = NOW()
                    WHERE task_id = $3
                    """,
                    next_utc, summary, task["task_id"],
                )
        else:
            now_iso = now_utc.isoformat()
            next_iso = next_utc.isoformat()

            def _upd() -> None:
                with self._sqlite_connect() as conn:
                    conn.execute(
                        """
                        UPDATE lumo_scheduled_tasks
                        SET next_run_at_utc = ?, last_run_at_utc = ?,
                            run_count = run_count + 1, last_summary = ?, updated_at = ?
                        WHERE task_id = ?
                        """,
                        (next_iso, now_iso, summary, now_iso, task["task_id"]),
                    )
                    conn.commit()

            await asyncio.to_thread(_upd)

        return {
            "task_id": task["task_id"],
            "conversation_id": task["conversation_id"],
            "message_id": msg_id,
            "sources_count": len(sources),
            "next_run_ist": format_ist_display(next_utc.isoformat()),
            "webhook": webhook_res,
        }

    async def tick_due_tasks(self, force_task_id: Optional[str] = None) -> Dict[str, Any]:
        """Executes all due active tasks (or one explicit task on Run Now)."""
        now_utc = datetime.now(timezone.utc)
        due_rows: List[Dict[str, Any]] = []

        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                if force_task_id:
                    recs = await conn.fetch("SELECT * FROM lumo_scheduled_tasks WHERE task_id = $1", force_task_id)
                else:
                    recs = await conn.fetch(
                        "SELECT * FROM lumo_scheduled_tasks WHERE status = 'active' AND next_run_at_utc <= NOW() ORDER BY next_run_at_utc ASC LIMIT 10"
                    )
                due_rows = [dict(r) for r in recs]
        else:
            now_iso = now_utc.isoformat()

            def _read_due() -> List[Dict[str, Any]]:
                with self._sqlite_connect() as conn:
                    if force_task_id:
                        cur = conn.execute("SELECT * FROM lumo_scheduled_tasks WHERE task_id = ?", (force_task_id,))
                    else:
                        cur= conn.execute(
                            "SELECT * FROM lumo_scheduled_tasks WHERE status = 'active' AND next_run_at_utc <= ? ORDER BY next_run_at_utc ASC LIMIT 10",
                            (now_iso,),
                        )
                    return [dict(r) for r in cur.fetchall()]

            due_rows = await asyncio.to_thread(_read_due)

        executed: List[Dict[str, Any]] = []
        for raw in due_rows:
            task = self._decode_row(raw)
            executed.append(await self._execute_single_task(task))

        return {
            "checked_at_ist": now_ist().strftime("%d %b %Y, %I:%M %p IST"),
            "executed_count": len(executed),
            "executed": executed,
        }


ist_scheduler = PersistentISTScheduler()
