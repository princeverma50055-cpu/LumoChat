from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace
import pytest

from app.ai.milestone1_interceptor import Milestone1StreamInterceptor
from app.ai.stream_persistence import format_sse_event, stream_checkpoint_store
from app.connectors.registry import execute_connector_action, list_connector_statuses
from app.connectors.store import ConnectorStore, connector_store


@pytest.mark.asyncio
async def test_encrypted_token_vault_and_honest_not_configured(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    for k in ("GITHUB_CLIENT_ID", "GITHUB_CLIENT_SECRET", "GOOGLE_CLIENT_ID", "YOUTUBE_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    db_path = tmp_path / "m4_conn.db"
    connector_store._sqlite_path = db_path

    # 1. Honest NOT_CONFIGURED when secrets missing
    statuses = {c["id"]: c for c in await list_connector_statuses(user_id="prince")}
    assert statuses["github"]["status"] == "NOT_CONFIGURED"
    assert statuses["gmail"]["status"] == "NOT_CONFIGURED"
    assert statuses["youtube"]["status"] == "NOT_CONFIGURED"
    assert statuses["web"]["status"] == "CONNECTED"

    # 2. Save OAuth token -> verify encrypted at rest (raw token NEVER in SQLite/Postgres row)
    secret_tok = "gho_super_secret_token_987654321"
    await connector_store.save_token(
        user_id="prince",
        connector_id="github",
        token_payload={"access_token": secret_tok},
        account_label="@princeverma",
    )
    with sqlite3.connect(str(db_path)) as conn:
        raw_db_val = conn.execute(
            "SELECT encrypted_token FROM lumo_connector_tokens WHERE user_id='prince' AND connector_id='github'"
        ).fetchone()[0]
    assert secret_tok not in raw_db_val
    dec = await connector_store.get_decrypted_token("prince", "github")
    assert dec["access_token"] == secret_tok


@pytest.mark.asyncio
async def test_confirm_gate_ssrf_webhook_and_refresh_persistence(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    db_path = tmp_path / "m4_actions.db"
    connector_store._sqlite_path = db_path
    stream_checkpoint_store._sqlite_path = tmp_path / "m4_ledger.db"

    # 1. Write action blocked without confirmed=True
    blocked = await execute_connector_action(
        user_id="prince",
        connector_id="github",
        action_name="open_pr",
        payload={"repo": "prince/lumo"},
        confirmed=False,
    )
    assert blocked["ok"] is False
    assert blocked["status"] == "CONFIRMATION_REQUIRED"

    # 2. Outbound webhook blocks private IPs (SSRF) even when confirmed=True
    ssrf = await execute_connector_action(
        user_id="prince",
        connector_id="webhooks",
        action_name="post_webhook",
        payload={"url": "https://127.0.0.1/hook", "body": {"ping": 1}},
        confirmed=True,
    )
    assert ssrf["ok"] is False
    assert ssrf["status"] == "SSRF_BLOCKED"

    # 3. SSE interceptor creates persistent Confirm/Cancel card for GitHub PR request
    payload = SimpleNamespace(
        conversation_id="conv-m4-pr",
        user_id="prince",
        model="lumo-lite",
        prompt="Open a GitHub PR for our new connector framework.",
    )
    interceptor = Milestone1StreamInterceptor.from_payload(payload)

    async def _fake_stream():
        yield format_sse_event("token", {"delta": "Drafted PR card below for your confirmation.", "model": "lumo-lite"})
        yield format_sse_event("pipeline_complete", {"finish_reason": "stop"})

    frames = [f async for f in interceptor.wrap_sse_stream(_fake_stream(), heartbeat_seconds=5.0)]
    action_frames = [f for f in frames if "event: connector_action" in f]
    assert len(action_frames) == 1

    # 4. Survives refresh: fresh store instance reads the same pending GitHub PR card
    fresh_store = ConnectorStore()
    fresh_store._sqlite_path = db_path
    pending = await fresh_store.list_proposals(user_id="prince", conversation_id="conv-m4-pr", status="pending")
    assert len(pending) == 1
    assert pending[0]["connector_id"] == "github"
    assert pending[0]["action_name"] == "open_pr"
