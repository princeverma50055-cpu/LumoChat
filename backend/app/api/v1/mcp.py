from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.ai.mcp_hub import mcp_hub
from app.net.safe_fetch import SSRFBlockedError

router = APIRouter(prefix="/mcp", tags=["MCP Hub"])


class RegisterMcpServerRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    endpoint_url: str = Field(..., min_length=8, max_length=2048)
    description: str = Field(default="", max_length=240)
    auth_header: Optional[str] = Field(default=None, max_length=512)


class CallMcpToolRequest(BaseModel):
    server_id: str = Field(..., min_length=2, max_length=100)
    tool_name: str = Field(..., min_length=1, max_length=120)
    arguments: Dict[str, Any] = Field(default_factory=dict)


@router.get("/servers")
async def list_mcp_servers():
    return {
        "servers": mcp_hub.list_servers(),
        "total_tools": len(mcp_hub.list_all_tools()),
        "audit": mcp_hub.list_audit_log(limit=15),
    }


@router.post("/servers")
async def register_mcp_server(payload: RegisterMcpServerRequest):
    try:
        reg = mcp_hub.register_remote_server(
            name=payload.name,
            endpoint_url=payload.endpoint_url,
            description=payload.description,
            auth_header=payload.auth_header,
        )
        synced = await mcp_hub.sync_server_tools(reg.id)
        return {"status": "REGISTERED", "server": synced.to_public_dict()}
    except SSRFBlockedError as exc:
        raise HTTPException(status_code=403, detail=f"SSRF Guard Blocked: {exc}") from exc


@router.post("/servers/{server_id}/sync")
async def sync_mcp_server(server_id: str):
    try:
        srv = await mcp_hub.sync_server_tools(server_id)
        return {"status": srv.status, "server": srv.to_public_dict()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/servers/{server_id}")
async def delete_mcp_server(server_id: str):
    if not mcp_hub.delete_server(server_id):
        raise HTTPException(
            status_code=400,
            detail="Server not found or built-in connectors cannot be deleted.",
        )
    return {"status": "DELETED", "server_id": server_id}


@router.get("/tools")
async def list_mcp_tools():
    return {
        "tools": mcp_hub.list_all_tools(),
        "openai_tools": mcp_hub.export_openai_tools(),
    }


@router.post("/tools/call")
async def invoke_mcp_tool(payload: CallMcpToolRequest):
    try:
        return await mcp_hub.call_tool(
            server_id=payload.server_id,
            tool_name=payload.tool_name,
            arguments=payload.arguments,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
