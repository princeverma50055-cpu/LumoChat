from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import ipaddress
import json
import logging
import os
import re
import socket
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
import uuid

import httpx

from app.net.safe_fetch import SSRFBlockedError

logger = logging.getLogger("lumo.ai.mcp_hub")

_BLOCKED_HOSTS = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "169.254.169.254",
    "0.0.0.0",
}
_MUTATING_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|EXEC|EXECUTE|COPY)\b",
    re.IGNORECASE,
)


def validate_mcp_endpoint_url(raw_url: str) -> str:
    """SSRF guard for remote MCP servers. Allows localhost only if LUMO_MCP_ALLOW_LOCAL=true."""
    url = (raw_url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise SSRFBlockedError("MCP server URL must use http:// or https://")

    host = (parsed.hostname or "").lower().strip()
    if not host:
        raise SSRFBlockedError("MCP server hostname is empty.")

    allow_local = os.getenv("LUMO_MCP_ALLOW_LOCAL", "false").lower() == "true"
    if not allow_local:
        if host in _BLOCKED_HOSTS or host.endswith(".local") or host.endswith(".internal"):
            raise SSRFBlockedError(f"Blocked internal MCP host: {host}")
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise SSRFBlockedError(f"Blocked private/reserved MCP IP: {host}")
        except ValueError:
            try:
                for info in socket.getaddrinfo(host, None):
                    ip = ipaddress.ip_address(info[4][0])
                    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                        raise SSRFBlockedError(f"MCP host '{host}' resolves to blocked IP: {info[4][0]}")
            except socket.gaierror as exc:
                raise SSRFBlockedError(f"DNS lookup failed for MCP host '{host}': {exc}") from exc

    return url


def validate_readonly_sql(query: str) -> str:
    """Ensures SQL tool only permits read-only SELECT/WITH/EXPLAIN queries."""
    cleaned = (query or "").strip().rstrip(";")
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")
    if _MUTATING_SQL_RE.search(cleaned):
        raise ValueError("Mutating SQL statements (INSERT/UPDATE/DELETE/DROP/ALTER) are blocked.")
    if not re.match(r"^(SELECT|WITH|EXPLAIN)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only SELECT, WITH, or EXPLAIN read-only queries are permitted.")
    return cleaned


@dataclass
class McpToolDefinition:
    server_id: str
    name: str
    description: str
    input_schema: Dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})

    @property
    def qualified_name(self) -> str:
        return f"{self.server_id}__{self.name}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "server_id": self.server_id,
            "name": self.name,
            "qualified_name": self.qualified_name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def to_openai_tool(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.qualified_name,
                "description": self.description[:512],
                "parameters": self.input_schema,
            },
        }


@dataclass
class McpServerRegistration:
    id: str
    name: str
    transport: str  # "builtin" | "http_jsonrpc"
    endpoint_url: str
    description: str
    enabled: bool = True
    auth_header: Optional[str] = None
    status: str = "READY"
    last_synced_at: Optional[str] = None
    last_error: Optional[str] = None
    tools: List[McpToolDefinition] = field(default_factory=list)

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "transport": self.transport,
            "endpoint_url": self.endpoint_url,
            "description": self.description,
            "enabled": self.enabled,
            "has_auth": bool(self.auth_header),
            "status": self.status,
            "last_synced_at": self.last_synced_at,
            "last_error": self.last_error,
            "tool_count": len(self.tools),
            "tools": [t.to_dict() for t in self.tools],
        }


@dataclass
class McpAuditEntry:
    id: str
    timestamp: str
    server_id: str
    tool_name: str
    status: str
    latency_ms: float
    output_preview: str
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "server_id": self.server_id,
            "tool_name": self.tool_name,
            "status": self.status,
            "latency_ms": self.latency_ms,
            "output_preview": self.output_preview,
            "error": self.error,
        }


class McpHubManager:
    """
    Production Model Context Protocol (MCP) Hub for LUMO AI.
    Manages built-in connectors + remote JSON-RPC 2.0 MCP servers,
    normalizes tool schemas for LLM function-calling, and logs every invocation.
    """

    def __init__(self) -> None:
        self._servers: Dict[str, McpServerRegistration] = {}
        self._audit_log: List[McpAuditEntry] = []
        self._register_builtin_connectors()

    def _register_builtin_connectors(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._servers["lumo-github"] = McpServerRegistration(
            id="lumo-github",
            name="GitHub Connector (Built-in)",
            transport="builtin",
            endpoint_url="https://api.github.com",
            description="Inspect public GitHub repositories, open issues, and file metadata.",
            enabled=True,
            status="READY",
            last_synced_at=now,
            tools=[
                McpToolDefinition(
                    server_id="lumo-github",
                    name="get_repo",
                    description="Fetch repository stars, language, branches, and description from GitHub.",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "owner": {"type": "string", "description": "GitHub username or org"},
                            "repo": {"type": "string", "description": "Repository name"},
                        },
                        "required": ["owner", "repo"],
                    },
                ),
                McpToolDefinition(
                    server_id="lumo-github",
                    name="list_issues",
                    description="List latest open issues for a GitHub repository.",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "owner": {"type": "string"},
                            "repo": {"type": "string"},
                            "limit": {"type": "integer", "default": 5},
                        },
                        "required": ["owner", "repo"],
                    },
                ),
            ],
        )

        self._servers["lumo-sql-guard"] = McpServerRegistration(
            id="lumo-sql-guard",
            name="PostgreSQL Read-Only Guard (Built-in)",
            transport="builtin",
            endpoint_url="internal://postgres-readonly",
            description="Validates read-only SQL queries and enforces zero-mutation safety.",
            enabled=True,
            status="READY",
            last_synced_at=now,
            tools=[
                McpToolDefinition(
                    server_id="lumo-sql-guard",
                    name="validate_query",
                    description="Validates whether a SQL query is strictly read-only (SELECT/WITH/EXPLAIN).",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "sql": {"type": "string", "description": "SQL query to validate"},
                        },
                        "required": ["sql"],
                    },
                ),
            ],
        )

        self._servers["lumo-http"] = McpServerRegistration(
            id="lumo-http",
            name="SSRF-Safe HTTP Connector (Built-in)",
            transport="builtin",
            endpoint_url="internal://safe-http",
            description="Executes SSRF-hardened GET requests against public JSON/REST APIs.",
            enabled=True,
            status="READY",
            last_synced_at=now,
            tools=[
                McpToolDefinition(
                    server_id="lumo-http",
                    name="fetch_json",
                    description="Fetches a public JSON endpoint safely with SSRF protection.",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "Public https:// URL"},
                        },
                        "required": ["url"],
                    },
                ),
            ],
        )

    def list_servers(self) -> List[Dict[str, Any]]:
        return [s.to_public_dict() for s in self._servers.values()]

    def list_all_tools(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for srv in self._servers.values():
            if not srv.enabled:
                continue
            for t in srv.tools:
                out.append(t.to_dict())
        return out

    def export_openai_tools(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for srv in self._servers.values():
            if not srv.enabled:
                continue
            for t in srv.tools:
                out.append(t.to_openai_tool())
        return out

    def list_audit_log(self, limit: int = 25) -> List[Dict[str, Any]]:
        return [a.to_dict() for a in reversed(self._audit_log[-limit:])]

    def register_remote_server(
        self,
        name: str,
        endpoint_url: str,
        description: str = "",
        auth_header: Optional[str] = None,
    ) -> McpServerRegistration:
        safe_url = validate_mcp_endpoint_url(endpoint_url)
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:28] or "mcp"
        server_id = f"{slug}-{uuid.uuid4().hex[:6]}"
        reg = McpServerRegistration(
            id=server_id,
            name=name.strip()[:100],
            transport="http_jsonrpc",
            endpoint_url=safe_url,
            description=(description or "Remote JSON-RPC 2.0 MCP Server").strip()[:240],
            enabled=True,
            auth_header=auth_header.strip() if auth_header else None,
            status="PENDING_SYNC",
        )
        self._servers[server_id] = reg
        return reg

    def delete_server(self, server_id: str) -> bool:
        srv = self._servers.get(server_id)
        if not srv or srv.transport == "builtin":
            return False
        del self._servers[server_id]
        return True

    async def _jsonrpc_call(
        self,
        srv: McpServerRegistration,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        timeout: float = 20.0,
    ) -> Dict[str, Any]:
        validate_mcp_endpoint_url(srv.endpoint_url)
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "LUMO-MCP-Hub/1.0",
        }
        if srv.auth_header:
            headers["Authorization"] = srv.auth_header

        payload = {
            "jsonrpc": "2.0",
            "id": uuid.uuid4().hex[:8],
            "method": method,
            "params": params or {},
        }
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            resp = await client.post(srv.endpoint_url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"MCP server HTTP {resp.status_code}: {resp.text[:200]}")
            data = resp.json()
            if "error" in data and data["error"]:
                raise RuntimeError(f"MCP JSON-RPC error: {data['error']}")
            return data.get("result") or {}

    async def sync_server_tools(self, server_id: str) -> McpServerRegistration:
        srv = self._servers.get(server_id)
        if not srv:
            raise KeyError(f"MCP server '{server_id}' not found.")
        if srv.transport == "builtin":
            srv.last_synced_at = datetime.now(timezone.utc).isoformat()
            srv.status = "READY"
            return srv

        try:
            await self._jsonrpc_call(
                srv,
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "clientInfo": {"name": "LUMO-AI", "version": "1.0.0"},
                    "capabilities": {},
                },
            )
            res = await self._jsonrpc_call(srv, "tools/list", {})
            raw_tools = res.get("tools") or []
            parsed_tools: List[McpToolDefinition] = []
            for t in raw_tools:
                if not isinstance(t, dict) or not t.get("name"):
                    continue
                parsed_tools.append(
                    McpToolDefinition(
                        server_id=srv.id,
                        name=str(t["name"]),
                        description=str(t.get("description") or ""),
                        input_schema=t.get("inputSchema")
                        if isinstance(t.get("inputSchema"), dict)
                        else {"type": "object", "properties": {}},
                    )
                )
            srv.tools = parsed_tools
            srv.status = "READY"
            srv.last_error = None
            srv.last_synced_at = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            srv.status = "ERROR"
            srv.last_error = str(exc)
        return srv

    async def _execute_builtin(
        self, server_id: str, tool_name: str, arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        if server_id == "lumo-github":
            owner = str(arguments.get("owner") or "").strip()
            repo = str(arguments.get("repo") or "").strip()
            if not owner or not repo:
                raise ValueError("Both 'owner' and 'repo' are required.")
            headers = {"Accept": "application/vnd.github+json", "User-Agent": "LUMO-MCP-Hub/1.0"}
            gh_token = os.getenv("GITHUB_TOKEN", "").strip()
            if gh_token:
                headers["Authorization"] = f"Bearer {gh_token}"

            async with httpx.AsyncClient(timeout=15.0) as client:
                if tool_name == "get_repo":
                    r = await client.get(f"https://api.github.com/repos/{owner}/{repo}", headers=headers)
                    if r.status_code >= 400:
                        raise RuntimeError(f"GitHub API HTTP {r.status_code}")
                    d = r.json()
                    return {
                        "full_name": d.get("full_name"),
                        "description": d.get("description"),
                        "stars": d.get("stargazers_count"),
                        "forks": d.get("forks_count"),
                        "language": d.get("language"),
                        "default_branch": d.get("default_branch"),
                        "open_issues": d.get("open_issues_count"),
                        "html_url": d.get("html_url"),
                    }
                if tool_name == "list_issues":
                    limit = max(1, min(int(arguments.get("limit") or 5), 20))
                    r = await client.get(
                        f"https://api.github.com/repos/{owner}/{repo}/issues?state=open&per_page={limit}",
                        headers=headers,
                    )
                    if r.status_code >= 400:
                        raise RuntimeError(f"GitHub API HTTP {r.status_code}")
                    return {
                        "issues": [
                            {
                                "number": i.get("number"),
                                "title": i.get("title"),
                                "state": i.get("state"),
                                "url": i.get("html_url"),
                            }
                            for i in r.json()
                            if isinstance(i, dict)
                        ]
                    }

        if server_id == "lumo-sql-guard" and tool_name == "validate_query":
            sql = validate_readonly_sql(str(arguments.get("sql") or ""))
            return {"valid_readonly": True, "normalized_sql": sql}

        if server_id == "lumo-http" and tool_name == "fetch_json":
            safe_url = validate_mcp_endpoint_url(str(arguments.get("url") or ""))
            async with httpx.AsyncClient(timeout=12.0, follow_redirects=False) as client:
                r = await client.get(safe_url, headers={"Accept": "application/json"})
                if r.status_code >= 400:
                    raise RuntimeError(f"HTTP {r.status_code}")
                return {"status_code": r.status_code, "data": r.json()}

        raise ValueError(f"Unknown built-in tool '{server_id}.{tool_name}'.")

    async def call_tool(
        self,
        server_id: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        srv = self._servers.get(server_id)
        if not srv or not srv.enabled:
            raise KeyError(f"MCP server '{server_id}' not found or disabled.")

        t0 = time.perf_counter()
        args = arguments or {}
        status_label = "SUCCESS"
        result_payload: Any = None
        err_msg: Optional[str] = None

        try:
            if srv.transport == "builtin":
                result_payload = await self._execute_builtin(server_id, tool_name, args)
            else:
                result_payload = await self._jsonrpc_call(
                    srv,
                    "tools/call",
                    {"name": tool_name, "arguments": args},
                )
        except Exception as exc:
            status_label = "ERROR"
            err_msg = str(exc)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        preview = json.dumps(result_payload, ensure_ascii=False)[:280] if result_payload is not None else ""
        audit = McpAuditEntry(
            id=f"mcp-{uuid.uuid4().hex[:8]}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            server_id=server_id,
            tool_name=tool_name,
            status=status_label,
            latency_ms=latency_ms,
            output_preview=preview,
            error=err_msg,
        )
        self._audit_log.append(audit)
        if len(self._audit_log) > 100:
            self._audit_log = self._audit_log[-100:]

        return {
            "status": status_label,
            "server_id": server_id,
            "tool_name": tool_name,
            "latency_ms": latency_ms,
            "result": result_payload,
            "error": err_msg,
        }


mcp_hub = McpHubManager()
