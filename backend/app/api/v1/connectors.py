from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.connectors.registry import (
    CONNECTOR_SPECS,
    execute_connector_action,
    list_connector_statuses,
)
from app.connectors.store import connector_store

router = APIRouter(prefix="/connectors", tags=["LUMO Encrypted Connector Framework"])


class ConnectRequest(BaseModel):
    connector_id: str = Field(..., min_length=2, max_length=60)
    user_id: str = Field(default="default", max_length=120)
    access_token: str = Field(..., min_length=4, max_length=4096)
    account_label: str = Field(default="", max_length=120)
    scopes: List[str] = Field(default_factory=list)


class ProposeActionRequest(BaseModel):
    user_id: str = Field(default="default", max_length=120)
    conversation_id: str = Field(default="", max_length=120)
    connector_id: str = Field(..., min_length=2, max_length=60)
    action_name: str = Field(..., min_length=2, max_length=80)
    title: str = Field(..., min_length=2, max_length=180)
    summary: str = Field(..., min_length=2, max_length=600)
    payload: Dict[str, Any] = Field(default_factory=dict)


class ExecuteReadRequest(BaseModel):
    user_id: str = Field(default="default", max_length=120)
    connector_id: str = Field(..., min_length=2, max_length=60)
    action_name: str = Field(..., min_length=2, max_length=80)
    payload: Dict[str, Any] = Field(default_factory=dict)


@router.get("/status")
async def connectors_status(user_id: str = Query(default="default")) -> Dict[str, Any]:
    items = await list_connector_statuses(user_id=user_id)
    return {
        "ready": True,
        "storage": connector_store.storage_status(),
        "connectors": items,
    }


@router.post("/connect")
async def connect_connector(payload: ConnectRequest) -> Dict[str, Any]:
    cid = payload.connector_id.strip().lower()
    if cid not in CONNECTOR_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown connector: {cid}")
    meta = await connector_store.save_token(
        user_id=payload.user_id,
        connector_id=cid,
        token_payload={"access_token": payload.access_token.strip()},
        account_label=payload.account_label.strip() or f"{CONNECTOR_SPECS[cid].name} Account",
        scopes=payload.scopes,
    )
    # Never echo access_token back to chat or logs
    return {"ok": True, **meta}


@router.delete("/{connector_id}")
async def disconnect_connector(
    connector_id: str,
    user_id: str = Query(default="default"),
) -> Dict[str, Any]:
    cid = connector_id.strip().lower()
    removed = await connector_store.delete_token(user_id=user_id, connector_id=cid)
    return {"disconnected": True, "connector_id": cid, "existed": removed}


@router.post("/execute-read")
async def execute_read_action(payload: ExecuteReadRequest) -> Dict[str, Any]:
    return await execute_connector_action(
        user_id=payload.user_id,
        connector_id=payload.connector_id,
        action_name=payload.action_name,
        payload=payload.payload,
        confirmed=False,
    )


@router.post("/propose")
async def propose_confirmable_action(payload: ProposeActionRequest) -> Dict[str, Any]:
    cid = payload.connector_id.strip().lower()
    if cid not in CONNECTOR_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown connector: {cid}")
    proposal = await connector_store.create_proposal(
        user_id=payload.user_id,
        conversation_id=payload.conversation_id,
        connector_id=cid,
        action_name=payload.action_name,
        title=payload.title,
        summary=payload.summary,
        payload=payload.payload,
    )
    return {"ok": True, "proposal": proposal}


@router.get("/actions")
async def list_pending_actions(
    user_id: str = Query(default="default"),
    conversation_id: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    actions = await connector_store.list_proposals(
        user_id=user_id,
        conversation_id=conversation_id,
        status=status,
        limit=20,
    )
    return {"actions": actions}


@router.post("/actions/{proposal_id}/confirm")
async def confirm_action(proposal_id: str) -> Dict[str, Any]:
    prop = await connector_store.get_proposal(proposal_id)
    if not prop:
        raise HTTPException(status_code=404, detail="Action proposal not found")
    if prop["status"] != "pending":
        return {"ok": prop["status"] == "executed", "proposal": prop}

    res = await execute_connector_action(
        user_id=prop["user_id"],
        connector_id=prop["connector_id"],
        action_name=prop["action_name"],
        payload=prop["payload"],
        confirmed=True,
    )
    new_status = "executed" if res.get("ok") else "failed"
    updated = await connector_store.update_proposal(proposal_id, status=new_status, result=res)
    return {"ok": bool(res.get("ok")), "proposal": updated, "execution": res}


@router.post("/actions/{proposal_id}/cancel")
async def cancel_action(proposal_id: str) -> Dict[str, Any]:
    prop = await connector_store.get_proposal(proposal_id)
    if not prop:
        raise HTTPException(status_code=404, detail="Action proposal not found")
    updated = await connector_store.update_proposal(
        proposal_id,
        status="cancelled",
        result={"cancelled": True, "side_effects": False},
    )
    return {"ok": True, "proposal": updated}
