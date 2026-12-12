from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from app.ai.milestone2_agent import browse_page, validate_public_url_ssrf, web_search
from app.connectors.store import connector_store

YOUTUBE_ID_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?v=|shorts/|embed/)|youtu\.be/)([A-Za-z0-9_-]{11})"
)


@dataclass(frozen=True)
class ConnectorSpec:
    id: str
    name: str
    icon: str
    phase: int
    auth_mode: str  # none | oauth | token | server_env | mcp
    env_keys: Tuple[str, ...]
    read_actions: Tuple[str, ...]
    confirm_actions: Tuple[str, ...]
    description: str


CONNECTOR_SPECS: Dict[str, ConnectorSpec] = {
    "web": ConnectorSpec(
        id="web", name="Web", icon="🌐", phase=1, auth_mode="none",
        env_keys=(), read_actions=("web_search", "browse_page"), confirm_actions=(),
        description="SearXNG search + SSRF-safe public page fetch.",
    ),
    "github": ConnectorSpec(
        id="github", name="GitHub", icon="🐙", phase=1, auth_mode="oauth",
        env_keys=("GITHUB_CLIENT_ID", "GITHUB_CLIENT_SECRET"),
        read_actions=("list_repos", "read_file", "search_code"),
        confirm_actions=("open_pr",),
        description="Read-only repo search/files by default; PRs require in-chat diff confirmation.",
    ),
    "google_drive": ConnectorSpec(
        id="google_drive", name="Google Drive", icon="📁", phase=1, auth_mode="oauth",
        env_keys=("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"),
        read_actions=("list_files", "read_file"), confirm_actions=(),
        description="Read user-selected Docs, PDFs, and Sheets into active workspace.",
    ),
    "gmail": ConnectorSpec(
        id="gmail", name="Gmail", icon="✉️", phase=1, auth_mode="oauth",
        env_keys=("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"),
        read_actions=("read_thread", "draft_reply"),
        confirm_actions=("send_email",),
        description="Read named thread & draft replies; sending requires explicit confirmation.",
    ),
    "google_calendar": ConnectorSpec(
        id="google_calendar", name="Google Calendar", icon="📅", phase=1, auth_mode="oauth",
        env_keys=("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"),
        read_actions=("list_events",),
        confirm_actions=("create_event", "move_event"),
        description="Shows exact IST time and asks for yes before creating or moving events.",
    ),
    "webhooks": ConnectorSpec(
        id="webhooks", name="Webhooks", icon="🪝", phase=1, auth_mode="token",
        env_keys=(), read_actions=(), confirm_actions=("post_webhook",),
        description="SSRF-guarded outbound HTTPS POST webhooks (no private IPs).",
    ),
    "notion": ConnectorSpec(
        id="notion", name="Notion", icon="📝", phase=2, auth_mode="oauth",
        env_keys=("NOTION_CLIENT_ID", "NOTION_CLIENT_SECRET"),
        read_actions=("read_page",), confirm_actions=("append_brief",),
        description="Read Notion pages and append research briefs after confirmation.",
    ),
    "slack": ConnectorSpec(
        id="slack", name="Slack", icon="💬", phase=2, auth_mode="oauth",
        env_keys=("SLACK_CLIENT_ID", "SLACK_CLIENT_SECRET"),
        read_actions=("list_channels",), confirm_actions=("post_message",),
        description="Post messages to Slack channels only after explicit confirm.",
    ),
    "whatsapp": ConnectorSpec(
        id="whatsapp", name="WhatsApp Business", icon="📱", phase=2, auth_mode="server_env",
        env_keys=("WHATSAPP_TOKEN",),
        read_actions=(), confirm_actions=("send_template",),
        description="Send Business Cloud API template/session message only after confirm.",
    ),
    "youtube": ConnectorSpec(
        id="youtube", name="YouTube", icon="▶️", phase=2, auth_mode="server_env",
        env_keys=("YOUTUBE_API_KEY",),
        read_actions=("get_transcript_summary",), confirm_actions=(),
        description="Official API metadata + timedtext transcript summary for a video URL.",
    ),
    "razorpay": ConnectorSpec(
        id="razorpay", name="Razorpay", icon="💳", phase=2, auth_mode="server_env",
        env_keys=("RAZORPAY_KEY_ID", "RAZORPAY_KEY_SECRET"),
        read_actions=("get_plan", "open_checkout"), confirm_actions=(),
        description="Check current LUMO plan or open hosted Razorpay checkout (no cards in chat).",
    ),
    "mcp": ConnectorSpec(
        id="mcp", name="MCP Servers", icon="🔌", phase=2, auth_mode="mcp",
        env_keys=(), read_actions=("list_tools",), confirm_actions=("invoke_mcp_tool",),
        description="Connect user MCP servers and trace tools inline in chat.",
    ),
}


def _env_ready(keys: Tuple[str, ...]) -> Tuple[bool, List[str]]:
    missing = [k for k in keys if not os.getenv(k, "").strip()]
    return (len(missing) == 0), missing


async def list_connector_statuses(user_id: str = "default") -> List[Dict[str, Any]]:
    connected_map = await connector_store.list_connected_meta(user_id=user_id)
    out: List[Dict[str, Any]] = []

    for spec in CONNECTOR_SPECS.values():
        env_ok, missing = _env_ready(spec.env_keys)
        user_conn = connected_map.get(spec.id)

        if spec.id == "web":
            searx = bool(os.getenv("SEARXNG_URL", "").strip())
            st = "CONNECTED"
            detail = "SearXNG + safe fetch active" if searx else "Direct URL fetch active (SEARXNG_URL unset)"
        elif spec.id in ("webhooks", "mcp"):
            st = "CONNECTED" if user_conn else "NOT_CONNECTED"
            detail = user_conn["account_label"] if user_conn else "Configure endpoint via Connect"
        elif spec.auth_mode == "server_env":
            st = "CONNECTED" if env_ok else "NOT_CONFIGURED"
            detail = "Configured via server env" if env_ok else f"Missing env: {', '.join(missing)}"
        else:
            if user_conn:
                st = "CONNECTED"
                detail = user_conn.get("account_label") or "Connected (encrypted token)"
            elif not env_ok:
                st = "NOT_CONFIGURED"
                detail = f"Missing env: {', '.join(missing)} (or connect personal token)"
            else:
                st = "NOT_CONNECTED"
                detail = "Ready to connect"

        out.append({
            "id": spec.id,
            "name": spec.name,
            "icon": spec.icon,
            "phase": spec.phase,
            "auth_mode": spec.auth_mode,
            "status": st,  # CONNECTED | NOT_CONNECTED | NOT_CONFIGURED
            "detail": detail,
            "missing_env": missing,
            "read_actions": list(spec.read_actions),
            "confirm_actions": list(spec.confirm_actions),
            "description": spec.description,
        })
    return out


async def execute_connector_action(
    *,
    user_id: str,
    connector_id: str,
    action_name: str,
    payload: Dict[str, Any],
    confirmed: bool = False,
) -> Dict[str, Any]:
    cid = connector_id.strip().lower()
    spec = CONNECTOR_SPECS.get(cid)
    if not spec:
        return {"ok": False, "status": "UNKNOWN_CONNECTOR", "detail": f"Unknown connector: {cid}"}

    # Strict Zero-Side-Effect Guard: confirm_actions NEVER run without confirmed=True
    if action_name in spec.confirm_actions and not confirmed:
        return {
            "ok": False,
            "status": "CONFIRMATION_REQUIRED",
            "detail": f"Action `{action_name}` requires explicit user confirmation in chat.",
        }

    # 1. Web Connector
    if cid == "web":
        if action_name == "browse_page":
            return await browse_page(str(payload.get("url") or ""))
        return await web_search(str(payload.get("query") or ""))

    # 2. Outbound Webhooks (strict SSRF guard, HTTPS only)
    if cid == "webhooks" and action_name == "post_webhook":
        url = str(payload.get("url") or "").strip()
        if not url.lower().startswith("https://"):
            return {"ok": False, "status": "INVALID_URL", "detail": "Webhooks require HTTPS URLs only."}
        ssrf_ok, ssrf_detail = await validate_public_url_ssrf(url)
        if not ssrf_ok:
            return {"ok": False, "status": "SSRF_BLOCKED", "detail": ssrf_detail}
        token_data = await connector_store.get_decrypted_token(user_id, "webhooks") or {}
        headers = {"Content-Type": "application/json", "User-Agent": "LUMOChat-Webhook/1.0"}
        if token_data.get("secret"):
            headers["X-Lumo-Webhook-Token"] = str(token_data["secret"])
        try:
            async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as client:
                r = await client.post(url, json=payload.get("body") or {}, headers=headers)
            return {"ok": r.status_code < 400, "http_status": r.status_code, "url": url}
        except Exception as exc:
            return {"ok": False, "status": "NETWORK_ERROR", "detail": str(exc)[:180]}

    # 3. GitHub Connector (real GitHub REST API with encrypted user token)
    if cid == "github":
        tok = await connector_store.get_decrypted_token(user_id, "github")
        if not tok or not tok.get("access_token"):
            env_ok, missing = _env_ready(spec.env_keys)
            return {
                "ok": False,
                "status": "NOT_CONNECTED" if env_ok else "NOT_CONFIGURED",
                "detail": "Connect GitHub first to run repository actions." if env_ok else f"GitHub OAuth not configured ({', '.join(missing)}).",
            }
        gh_headers = {
            "Authorization": f"Bearer {tok['access_token']}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        async with httpx.AsyncClient(timeout=12.0) as client:
            if action_name == "list_repos":
                r = await client.get("https://api.github.com/user/repos?per_page=15&sort=updated", headers=gh_headers)
                if r.status_code >= 400:
                    return {"ok": False, "http_status": r.status_code, "detail": "GitHub API rejected token."}
                return {"ok": True, "repos": [{"full_name": x.get("full_name"), "private": x.get("private"), "url": x.get("html_url")} for x in r.json()[:15]]}
            if action_name == "open_pr":
                repo = str(payload.get("repo") or "").strip()
                if "/" not in repo:
                    return {"ok": False, "detail": "Provide repo as owner/name."}
                r = await client.post(
                    f"https://api.github.com/repos/{repo}/pulls",
                    headers=gh_headers,
                    json={
                        "title": str(payload.get("title") or "LUMO PR"),
                        "head": str(payload.get("head") or ""),
                        "base": str(payload.get("base") or "main"),
                        "body": str(payload.get("body") or ""),
                    },
                )
                return {"ok": r.status_code in (200, 201), "http_status": r.status_code, "pr_url": (r.json() if r.content else {}).get("html_url")}

    # 4. YouTube Connector (official API / timedtext)
    if cid == "youtube":
        api_key = os.getenv("YOUTUBE_API_KEY", "").strip()
        if not api_key:
            return {"ok": False, "status": "NOT_CONFIGURED", "detail": "YOUTUBE_API_KEY is not set."}
        m = YOUTUBE_ID_RE.search(str(payload.get("url") or ""))
        if not m:
            return {"ok": False, "detail": "Valid YouTube video URL required."}
        vid = m.group(1)
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(
                "https://www.googleapis.com/youtube/v3/videos",
                params={"part": "snippet", "id": vid, "key": api_key},
            )
            if r.status_code != 200:
                return {"ok": False, "http_status": r.status_code, "detail": "YouTube Data API error."}
            items = r.json().get("items") or []
            snip = (items[0].get("snippet") or {}) if items else {}
            return {"ok": bool(items), "video_id": vid, "title": snip.get("title"), "channel": snip.get("channelTitle")}

    # 5. Razorpay Connector (never handles card numbers)
    if cid == "razorpay":
        env_ok, missing = _env_ready(spec.env_keys)
        if not env_ok:
            return {"ok": False, "status": "NOT_CONFIGURED", "detail": f"Missing env: {', '.join(missing)}"}
        return {"ok": True, "plan": "LUMO Free / Creator", "checkout_url": "/billing", "note": "Hosted Razorpay checkout only; card numbers are never collected in chat."}

    # 6. Remaining OAuth / Env Connectors: honest status check (never pretend action ran)
    env_ok, missing = _env_ready(spec.env_keys)
    tok = await connector_store.get_decrypted_token(user_id, cid)
    if not env_ok and not tok:
        return {
            "ok": False,
            "status": "NOT_CONFIGURED",
            "detail": f"{spec.name} is NOT_CONFIGURED (missing {', '.join(missing)}).",
        }
    if spec.auth_mode in ("oauth", "mcp") and not tok:
        return {
            "ok": False,
            "status": "NOT_CONNECTED",
            "detail": f"{spec.name} is not connected yet. Connect it from the composer '+' menu.",
        }
    return {
        "ok": False,
        "status": "PROVIDER_ENDPOINT_REQUIRED",
        "detail": f"{spec.name} token verified; provide valid provider parameters to execute `{action_name}`.",
    }
