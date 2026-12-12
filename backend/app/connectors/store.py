from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Dict, List, Optional
import uuid

logger = logging.getLogger("lumo.connectors.store")


class TokenVaultCipher:
    """
    Encrypts connector OAuth/API tokens at rest before writing to Postgres/SQLite.
    Uses `cryptography.fernet.Fernet` when installed, with an authenticated HMAC-SHA256
    stream cipher fallback so secrets are NEVER persisted in plaintext.
    """

    def __init__(self) -> None:
        raw_secret = (
            os.getenv("CONNECTOR_ENCRYPTION_KEY")
            or os.getenv("JWT_SECRET_KEY")
            or os.getenv("SECRET_KEY")
            or "lumo-dev-ephemeral-connector-key-set-CONNECTOR_ENCRYPTION_KEY"
        ).encode("utf-8")
        self._key_bytes = hashlib.sha256(raw_secret).digest()
        self._fernet: Any = None
        try:
            from cryptography.fernet import Fernet  # type: ignore

            self._fernet = Fernet(base64.urlsafe_b64encode(self._key_bytes))
        except Exception:
            self._fernet = None

    def encrypt(self, payload: Dict[str, Any]) -> str:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if self._fernet is not None:
            return "f1:" + self._fernet.encrypt(raw).decode("ascii")

        nonce = secrets.token_bytes(16)
        ks = bytearray()
        counter = 0
        while len(ks) < len(raw):
            ks.extend(
                hmac.new(
                    self._key_bytes, nonce + counter.to_bytes(4, "big"), hashlib.sha256
                ).digest()
            )
            counter += 1
        ct = bytes(a ^ b for a, b in zip(raw, ks[: len(raw)]))
        tag = hmac.new(self._key_bytes, nonce + ct, hashlib.sha256).digest()
        return "h1:" + base64.urlsafe_b64encode(nonce + tag + ct).decode("ascii")

    def decrypt(self, token_str: str) -> Dict[str, Any]:
        if not token_str:
            return {}
        if token_str.startswith("f1:") and self._fernet is not None:
            raw = self._fernet.decrypt(token_str[3:].encode("ascii"))
            return json.loads(raw.decode("utf-8"))
        if token_str.startswith("h1:"):
            blob = base64.urlsafe_b64decode(token_str[3:].encode("ascii"))
            nonce, tag, ct = blob[:16], blob[16:48], blob[48:]
            expected = hmac.new(self._key_bytes, nonce + ct, hashlib.sha256).digest()
            if not hmac.compare_digest(tag, expected):
                raise ValueError("Encrypted connector token failed integrity check")
            ks = bytearray()
            counter = 0
            while len(ks) < len(ct):
                ks.extend(
                    hmac.new(
                        self._key_bytes, nonce + counter.to_bytes(4, "big"), hashlib.sha256
                    ).digest()
                )
                counter += 1
            raw = bytes(a ^ b for a, b in zip(ct, ks[: len(ct)]))
            return json.loads(raw.decode("utf-8"))
        raise ValueError("Unsupported encrypted token format")


_PG_DDL = """
CREATE TABLE IF NOT EXISTS lumo_connector_tokens (
    user_id TEXT NOT NULL,
    connector_id TEXT NOT NULL,
    account_label TEXT NOT NULL DEFAULT '',
    scopes_json TEXT NOT NULL DEFAULT '[]',
    encrypted_token TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (user_id, connector_id)
);

CREATE TABLE IF NOT EXISTS lumo_connector_actions (
    proposal_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    conversation_id TEXT NOT NULL DEFAULT '',
    connector_id TEXT NOT NULL,
    action_name TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    result_json TEXT NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_lumo_conn_act_conv
    ON lumo_connector_actions (user_id, conversation_id, status, updated_at DESC);
"""

_SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS lumo_connector_tokens (
    user_id TEXT NOT NULL,
    connector_id TEXT NOT NULL,
    account_label TEXT NOT NULL DEFAULT '',
    scopes_json TEXT NOT NULL DEFAULT '[]',
    encrypted_token TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, connector_id)
);

CREATE TABLE IF NOT EXISTS lumo_connector_actions (
    proposal_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    conversation_id TEXT NOT NULL DEFAULT '',
    connector_id TEXT NOT NULL,
    action_name TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    result_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lumo_conn_act_conv
    ON lumo_connector_actions (user_id, conversation_id, status, updated_at DESC);
"""


class ConnectorStore:
    def __init__(self) -> None:
        self._cipher = TokenVaultCipher()
        self._pg_pool: Any = None
        self._pg_initialized = False
        self._sqlite_path = Path(
            os.getenv("LUMO_CONNECTORS_SQLITE_PATH", "/tmp/lumo_connectors.db")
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
                logger.warning("Postgres connector store unavailable, using SQLite fallback: %s", exc)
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
            "encrypted_at_rest": True,
            "persistent": True,
        }

    async def save_token(
        self,
        *,
        user_id: str,
        connector_id: str,
        token_payload: Dict[str, Any],
        account_label: str = "",
        scopes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        uid = (user_id or "default").strip() or "default"
        cid = connector_id.strip().lower()
        enc = self._cipher.encrypt(token_payload)
        scopes_json = json.dumps(scopes or [])
        now_iso = datetime.now(timezone.utc).isoformat()

        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO lumo_connector_tokens (user_id, connector_id, account_label, scopes_json, encrypted_token, updated_at)
                    VALUES ($1,$2,$3,$4,$5,NOW())
                    ON CONFLICT (user_id, connector_id) DO UPDATE SET
                        account_label = EXCLUDED.account_label,
                        scopes_json = EXCLUDED.scopes_json,
                        encrypted_token = EXCLUDED.encrypted_token,
                        updated_at = NOW()
                    """,
                    uid, cid, account_label[:120], scopes_json, enc,
                )
        else:
            def _write() -> None:
                with self._sqlite_connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO lumo_connector_tokens (user_id, connector_id, account_label, scopes_json, encrypted_token, updated_at)
                        VALUES (?,?,?,?,?,?)
                        ON CONFLICT (user_id, connector_id) DO UPDATE SET
                            account_label = excluded.account_label,
                            scopes_json = excluded.scopes_json,
                            encrypted_token = excluded.encrypted_token,
                            updated_at = excluded.updated_at
                        """,
                        (uid, cid, account_label[:120], scopes_json, enc, now_iso),
                    )
                    conn.commit()

            await asyncio.to_thread(_write)

        return {"connected": True, "connector_id": cid, "account_label": account_label[:120], "scopes": scopes or []}

    async def get_decrypted_token(self, user_id: str, connector_id: str) -> Optional[Dict[str, Any]]:
        uid = (user_id or "default").strip() or "default"
        cid = connector_id.strip().lower()
        enc: Optional[str] = None
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT encrypted_token FROM lumo_connector_tokens WHERE user_id = $1 AND connector_id = $2",
                    uid, cid,
                )
                enc = str(row["encrypted_token"]) if row else None
        else:
            def _read() -> Optional[str]:
                with self._sqlite_connect() as conn:
                    row = conn.execute(
                        "SELECT encrypted_token FROM lumo_connector_tokens WHERE user_id = ? AND connector_id = ?",
                        (uid, cid),
                    ).fetchone()
                    return str(row["encrypted_token"]) if row else None

            enc = await asyncio.to_thread(_read)
        return self._cipher.decrypt(enc) if enc else None

    async def list_connected_meta(self, user_id: str = "default") -> Dict[str, Dict[str, Any]]:
        uid = (user_id or "default").strip() or "default"
        rows: List[Dict[str, Any]] = []
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                recs = await conn.fetch(
                    "SELECT connector_id, account_label, scopes_json, updated_at FROM lumo_connector_tokens WHERE user_id = $1",
                    uid,
                )
                rows = [dict(r) for r in recs]
        else:
            def _read() -> List[Dict[str, Any]]:
                with self._sqlite_connect() as conn:
                    cur = conn.execute(
                        "SELECT connector_id, account_label, scopes_json, updated_at FROM lumo_connector_tokens WHERE user_id = ?",
                        (uid,),
                    )
                    return [dict(r) for r in cur.fetchall()]

            rows = await asyncio.to_thread(_read)

        meta: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            up = r["updated_at"]
            meta[str(r["connector_id"])] = {
                "account_label": str(r.get("account_label") or ""),
                "scopes": json.loads(r.get("scopes_json") or "[]"),
                "updated_at": up.isoformat() if hasattr(up, "isoformat") else str(up),
            }
        return meta

    async def delete_token(self, user_id: str, connector_id: str) -> bool:
        uid = (user_id or "default").strip() or "default"
        cid = connector_id.strip().lower()
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                res = await conn.execute(
                    "DELETE FROM lumo_connector_tokens WHERE user_id = $1 AND connector_id = $2",
                    uid, cid,
                )
                return not res.endswith(" 0")

        def _del() -> bool:
            with self._sqlite_connect() as conn:
                cur = conn.execute(
                    "DELETE FROM lumo_connector_tokens WHERE user_id = ? AND connector_id = ?",
                    (uid, cid),
                )
                conn.commit()
                return cur.rowcount > 0

        return await asyncio.to_thread(_del)

    async def create_proposal(
        self,
        *,
        user_id: str,
        conversation_id: str,
        connector_id: str,
        action_name: str,
        title: str,
        summary: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        pid = f"act-{uuid.uuid4().hex[:12]}"
        uid = (user_id or "default").strip() or "default"
        now_iso = datetime.now(timezone.utc).isoformat()
        payload_json = json.dumps(payload or {}, ensure_ascii=False)

        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO lumo_connector_actions (
                        proposal_id, user_id, conversation_id, connector_id, action_name,
                        title, summary, payload_json, status, result_json, created_at, updated_at
                    )
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,'pending','{}',NOW(),NOW())
                    """,
                    pid, uid, conversation_id, connector_id, action_name, title[:180], summary[:600], payload_json,
                )
        else:
            def _ins() -> None:
                with self._sqlite_connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO lumo_connector_actions (
                            proposal_id, user_id, conversation_id, connector_id, action_name,
                            title, summary, payload_json, status, result_json, created_at, updated_at
                        )
                        VALUES (?,?,?,?,?,?,?,?,'pending','{}',?,?)
                        """,
                        (pid, uid, conversation_id, connector_id, action_name, title[:180], summary[:600], payload_json, now_iso, now_iso),
                    )
                    conn.commit()

            await asyncio.to_thread(_ins)

        return {
            "proposal_id": pid,
            "user_id": uid,
            "conversation_id": conversation_id,
            "connector_id": connector_id,
            "action_name": action_name,
            "title": title[:180],
            "summary": summary[:600],
            "payload": payload or {},
            "status": "pending",
            "result": {},
            "created_at": now_iso,
            "updated_at": now_iso,
        }

    async def get_proposal(self, proposal_id: str) -> Optional[Dict[str, Any]]:
        pool = await self._ensure_postgres()
        row: Optional[Dict[str, Any]] = None
        if pool is not None:
            async with pool.acquire() as conn:
                rec = await conn.fetchrow(
                    "SELECT * FROM lumo_connector_actions WHERE proposal_id = $1", proposal_id
                )
                row = dict(rec) if rec else None
        else:
            def _read() -> Optional[Dict[str, Any]]:
                with self._sqlite_connect() as conn:
                    rec = conn.execute(
                        "SELECT * FROM lumo_connector_actions WHERE proposal_id = ?", (proposal_id,)
                    ).fetchone()
                    return dict(rec) if rec else None

            row = await asyncio.to_thread(_read)
        return self._decode_action_row(row) if row else None

    async def update_proposal(
        self, proposal_id: str, *, status: str, result: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        now_iso = datetime.now(timezone.utc).isoformat()
        res_json = json.dumps(result or {}, ensure_ascii=False)
        pool = await self._ensure_postgres()
        if pool is not None:
            async with pool.acquire() as conn:
                await conn.execute(
                    "UPDATE lumo_connector_actions SET status = $1, result_json = $2, updated_at = NOW() WHERE proposal_id = $3",
                    status, res_json, proposal_id,
                )
        else:
            def _upd() -> None:
                with self._sqlite_connect() as conn:
                    conn.execute(
                        "UPDATE lumo_connector_actions SET status = ?, result_json = ?, updated_at = ? WHERE proposal_id = ?",
                        (status, res_json, now_iso, proposal_id),
                    )
                    conn.commit()

            await asyncio.to_thread(_upd)
        return await self.get_proposal(proposal_id)

    async def list_proposals(
        self,
        *,
        user_id: str = "default",
        conversation_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        uid = (user_id or "default").strip() or "default"
        pool = await self._ensure_postgres()
        rows: List[Dict[str, Any]] = []
        if pool is not None:
            async with pool.acquire() as conn:
                clauses = ["user_id = $1"]
                args: List[Any] = [uid]
                if conversation_id:
                    args.append(conversation_id)
                    clauses.append(f"conversation_id = ${len(args)}")
                if status:
                    args.append(status)
                    clauses.append(f"status = ${len(args)}")
                args.append(limit)
                sql = (
                    "SELECT * FROM lumo_connector_actions WHERE "
                    + " AND ".join(clauses)
                    + f" ORDER BY updated_at DESC LIMIT ${len(args)}"
                )
                rows = [dict(r) for r in await conn.fetch(sql, *args)]
        else:
            def _read() -> List[Dict[str, Any]]:
                with self._sqlite_connect() as conn:
                    clauses = ["user_id = ?"]
                    args_l: List[Any] = [uid]
                    if conversation_id:
                        args_l.append(conversation_id)
                        clauses.append("conversation_id = ?")
                    if status:
                        args_l.append(status)
                        clauses.append("status = ?")
                    args_l.append(limit)
                    sql = (
                        "SELECT * FROM lumo_connector_actions WHERE "
                        + " AND ".join(clauses)
                        + " ORDER BY updated_at DESC LIMIT ?"
                    )
                    return [dict(r) for r in conn.execute(sql, tuple(args_l)).fetchall()]

            rows = await asyncio.to_thread(_read)
        return [self._decode_action_row(r) for r in rows]

    @staticmethod
    def _decode_action_row(r: Dict[str, Any]) -> Dict[str, Any]:
        cr, up = r.get("created_at"), r.get("updated_at")
        return {
            "proposal_id": str(r["proposal_id"]),
            "user_id": str(r["user_id"]),
            "conversation_id": str(r.get("conversation_id") or ""),
            "connector_id": str(r["connector_id"]),
            "action_name": str(r["action_name"]),
            "title": str(r["title"]),
            "summary": str(r["summary"]),
            "payload": json.loads(r.get("payload_json") or "{}"),
            "status": str(r["status"]),
            "result": json.loads(r.get("result_json") or "{}"),
            "created_at": cr.isoformat() if hasattr(cr, "isoformat") else str(cr or ""),
            "updated_at": up.isoformat() if hasattr(up, "isoformat") else str(up or ""),
        }


connector_store = ConnectorStore()
