from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.ai.stream_persistence import stream_checkpoint_store
from app.security.privacy_vault import EphemeralVaultSession

router = APIRouter(prefix="/chat/ledger", tags=["LUMO Trust & Stream Ledger"])


class CheckpointRequest(BaseModel):
    message_id: str = Field(..., min_length=2, max_length=120)
    conversation_id: str = Field(..., min_length=2, max_length=120)
    role: str = Field(default="assistant", pattern="^(user|assistant)$")
    content: str = Field(default="", max_length=200_000)
    status: str = Field(default="partial", pattern="^(streaming|partial|complete|aborted)$")
    model_id: str = Field(default="", max_length=120)
    finish_reason: str = Field(default="", max_length=64)
    continuation_count: int = Field(default=0, ge=0, le=50)
    routing_reason: Optional[str] = Field(default=None, max_length=220)
    firewall_summary: Dict[str, Any] = Field(default_factory=dict)
    sources: List[Dict[str, Any]] = Field(default_factory=list)


class FirewallInspectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=64_000)


@router.get("/status")
async def ledger_status() -> Dict[str, Any]:
    return {"ready": True, "storage": stream_checkpoint_store.storage_status()}


@router.post("/firewall-scan")
async def firewall_scan_ephemeral(payload: FirewallInspectRequest) -> Dict[str, Any]:
    """Runs ephemeral Indian PII scan without storing raw values anywhere."""
    vault = EphemeralVaultSession()
    sanitized = vault.redact_text(payload.text)
    summary = vault.get_public_summary()
    vault.wipe()
    return {"sanitized_preview_length": len(sanitized), "firewall": summary}


@router.post("/checkpoint", status_code=status.HTTP_200_OK)
async def save_checkpoint(payload: CheckpointRequest) -> Dict[str, Any]:
    try:
        # Defense-in-depth: never store unredacted Indian PII in the persistent ledger
        vault = EphemeralVaultSession()
        safe_content = vault.redact_text(payload.content)
        fw_summary = payload.firewall_summary or vault.get_public_summary()
        vault.wipe()

        entry = await stream_checkpoint_store.upsert_checkpoint(
            message_id=payload.message_id,
            conversation_id=payload.conversation_id,
            role=payload.role,
            content=safe_content,
            status=payload.status,
            model_id=payload.model_id,
            finish_reason=payload.finish_reason,
            continuation_count=payload.continuation_count,
            routing_reason=payload.routing_reason,
            firewall_summary=fw_summary,
            sources=payload.sources,
        )
        return {"saved": True, "entry": entry.to_dict()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ledger checkpoint failed: {exc}") from exc


@router.get("/{conversation_id}")
async def get_conversation_ledger(
    conversation_id: str,
    limit: int = Query(default=80, ge=1, le=200),
) -> Dict[str, Any]:
    entries = await stream_checkpoint_store.list_conversation(conversation_id.strip(), limit=limit)
    return {
        "conversation_id": conversation_id.strip(),
        "storage": stream_checkpoint_store.storage_status(),
        "entries": [e.to_dict() for e in entries],
    }
