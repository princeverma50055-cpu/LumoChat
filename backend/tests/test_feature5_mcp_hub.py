from __future__ import annotations

import pytest

from backend.app.ai.mcp_hub import McpHubManager, validate_mcp_endpoint_url, validate_readonly_sql
from backend.app.net.safe_fetch import SSRFBlockedError


def test_mcp_ssrf_guard_blocks_private_targets() -> None:
    for bad in ("http://127.0.0.1:9000/rpc", "http://169.254.169.254/latest", "ftp://evil.com"):
        with pytest.raises(SSRFBlockedError):
            validate_mcp_endpoint_url(bad)


def test_sql_guard_allows_select_and_blocks_mutations() -> None:
    assert validate_readonly_sql("SELECT id, email FROM users LIMIT 5;") == "SELECT id, email FROM users LIMIT 5"
    for bad_sql in (
        "DROP TABLE users",
        "DELETE FROM users WHERE id = 1",
        "SELECT 1; DROP TABLE users",
        "UPDATE users SET status = 'ADMIN'",
    ):
        with pytest.raises(ValueError):
            validate_readonly_sql(bad_sql)


@pytest.mark.asyncio
async def test_mcp_hub_builtin_sql_tool_and_openai_export() -> None:
    hub = McpHubManager()
    openai_tools = hub.export_openai_tools()
    assert len(openai_tools) >= 4

    res = await hub.call_tool(
        "lumo-sql-guard",
        "validate_query",
        {"sql": "SELECT count(*) FROM conversations"},
    )
    assert res["status"] == "SUCCESS"
    assert res["result"]["valid_readonly"] is True
