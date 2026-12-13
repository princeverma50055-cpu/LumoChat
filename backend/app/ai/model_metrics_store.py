from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("lumo.ai.model_metrics")

IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "models_config.json"


def load_models_config() -> Dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def today_ist_str() -> str:
    return datetime.now(IST_TZ).strftime("%Y-%m-%d")


_PG_DDL = """
CREATE TABLE IF NOT EXISTS lumo_model_metrics (
    model_key TEXT PRIMARY KEY,
    requests_count INTEGER NOT NULL DEFAULT 0,
    errors_count INTEGER NOT NULL DEFAULT 0,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    last_error TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS lumo_user_daily_quota (
    user_id TEXT NOT NULL,
    mode_slug TEXT NOT NULL,
    day_ist TEXT NOT NULL,
    used_count INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (user_id, mode_slug, day_ist)
);
"""

_SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS lumo_model_metrics (
    model_key TEXT PRIMARY KEY,
    requests_count INTEGER NOT NULL DEFAULT 0,
    errors_count INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_error TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lumo_user_daily_quota (
    user_id TEXT NOT NULL,
    mode_slug TEXT NOT NULL,
    day_ist TEXT NOT NULL,
    used_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, mode_slug, day_ist)
);
"""


class ModelMetricsAndQuotaStore:
    def __init__(self) -> None:
        self._pg_pool: Any = None
        self._sqlite_path = Path(
            os.getenv("LUMO_MODEL_METRICS_SQLITE_PATH", "/tmp/lumo_model_metrics.db")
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
                return pool
            except Exception as exc:
                logger.warning("Postgres metrics store unavailable, using SQLite fallback: %s", exc)
                return None

    def _sqlite_connect(self) -> sqlite3.Connection:
        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._sqlite_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.executescript(_SQLITE_DDL)
        return conn

    async def record_attempt(self, model_key: str, *, success: bool, error_msg: str = "") -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        err_inc = 0 if success else 1
        err_str = "" if success else (error_msg or "unknown_error")[:240]

        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO lumo_model_metrics (model_key, requests_count, errors_count, enabled, last_error, updated_at)
                    VALUES ($1, 1, $2, TRUE, $3, NOW())
                    ON CONFLICT (model_key) DO UPDATE SET
                        requests_count = lumo_model_metrics.requests_count + 1,
                        errors_count = lumo_model_metrics.errors_count + $2,
                        last_error = CASE WHEN $2 > 0 THEN $3 ELSE lumo_model_metrics.last_error END,
                        updated_at = NOW()
                    """,
                    model_key, err_inc, err_str,
                )
            return

        def _write() -> None:
            with self._sqlite_connect() as conn:
                conn.execute(
                    """
                    INSERT INTO lumo_model_metrics (model_key, requests_count, errors_count, enabled, last_error, updated_at)
                    VALUES (?, 1, ?, 1, ?, ?)
                    ON CONFLICT (model_key) DO UPDATE SET
                        requests_count = requests_count + 1,
                        errors_count = errors_count + excluded.errors_count,
                        last_error = CASE WHEN excluded.errors_count > 0 THEN excluded.last_error ELSE last_error END,
                        updated_at = excluded.updated_at
                    """,
                    (model_key, err_inc, err_str, now_iso),
                )
                conn.commit()

        await asyncio.to_thread(_write)

    async def set_model_enabled(self, model_key: str, enabled: bool) -> Dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO lumo_model_metrics (model_key, requests_count, errors_count, enabled, last_error, updated_at)
                    VALUES ($1, 0, 0, $2, '', NOW())
                    ON CONFLICT (model_key) DO UPDATE SET enabled = $2, updated_at = NOW()
                    """,
                    model_key, bool(enabled),
                )
        else:
            def _upd() -> None:
                with self._sqlite_connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO lumo_model_metrics (model_key, requests_count, errors_count, enabled, last_error, updated_at)
                        VALUES (?, 0, 0, ?, '', ?)
                        ON CONFLICT (model_key) DO UPDATE SET enabled = excluded.enabled, updated_at = excluded.updated_at
                        """,
                        (model_key, 1 if enabled else 0, now_iso),
                    )
                    conn.commit()

            await asyncio.to_thread(_upd)
        return {"model_key": model_key, "enabled": bool(enabled)}

    async def get_all_metrics(self) -> Dict[str, Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                rows = [dict(r) for r in await conn.fetch("SELECT * FROM lumo_model_metrics")]
        else:
            def _read() -> List[Dict[str, Any]]:
                with self._sqlite_connect() as conn:
                    return [dict(r) for r in conn.execute("SELECT * FROM lumo_model_metrics").fetchall()]

            rows = await asyncio.to_thread(_read)

        return {
            str(r["model_key"]): {
                "requests": int(r.get("requests_count") or 0),
                "errors": int(r.get("errors_count") or 0),
                "enabled": bool(r.get("enabled", True)),
                "last_error": str(r.get("last_error") or ""),
            }
            for r in rows
        }

    async def check_and_consume_daily_quota(
        self, *, user_id: str, mode_slug: str
    ) -> Tuple[bool, int, int]:
        """
        Enforces per-user daily IST limits from models_config.json:
          - lumo-lite: 30
          - lumo-pro: 20
          - lumo-pro-ultra: 10
        Returns (allowed, used_after_or_current, limit).
        """
        cfg = load_models_config()
        mode_cfg = (cfg.get("modes") or {}).get(mode_slug)
        if not mode_cfg:
            return False, 0, 0

        limit = int(mode_cfg.get("daily_limit") or 10)
        uid = (user_id or "default").strip() or "default"
        day = today_ist_str()
        now_iso = datetime.now(timezone.utc).isoformat()

        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT used_count FROM lumo_user_daily_quota WHERE user_id=$1 AND mode_slug=$2 AND day_ist=$3",
                    uid, mode_slug, day,
                )
                cur = int(row["used_count"]) if row else 0
                if cur >= limit:
                    return False, cur, limit
                await conn.execute(
                    """
                    INSERT INTO lumo_user_daily_quota (user_id, mode_slug, day_ist, used_count, updated_at)
                    VALUES ($1, $2, $3, 1, NOW())
                    ON CONFLICT (user_id, mode_slug, day_ist) DO UPDATE SET
                        used_count = lumo_user_daily_quota.used_count + 1,
                        updated_at = NOW()
                    """,
                    uid, mode_slug, day,
                )
                return True, cur + 1, limit

        def _sqlite_quota() -> Tuple[bool, int, int]:
            with self._sqlite_connect() as conn:
                row = conn.execute(
                    "SELECT used_count FROM lumo_user_daily_quota WHERE user_id=? AND mode_slug=? AND day_ist=?",
                    (uid, mode_slug, day),
                ).fetchone()
                cur = int(row["used_count"]) if row else 0
                if cur >= limit:
                    return False, cur, limit
                conn.execute(
                    """
                    INSERT INTO lumo_user_daily_quota (user_id, mode_slug, day_ist, used_count, updated_at)
                    VALUES (?, ?, ?, 1, ?)
                    ON CONFLICT (user_id, mode_slug, day_ist) DO UPDATE SET
                        used_count = used_count + 1,
                        updated_at = excluded.updated_at
                    """,
                    (uid, mode_slug, day, now_iso),
                )
                conn.commit()
                return True, cur + 1, limit

        return await asyncio.to_thread(_sqlite_quota)


model_metrics_store = ModelMetricsAndQuotaStore()
