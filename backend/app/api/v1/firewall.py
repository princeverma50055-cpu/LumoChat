from __future__ import annotations

import json
from typing import AsyncGenerator, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai.prompt_firewall import FirewallPolicy, prompt_firewall

router = APIRouter(prefix="/firewall", tags=["Zero-Trust Prompt Firewall & PII Vault"])


class InspectPromptRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=24000)
    policy: Optional[FirewallPolicy] = Field(default=None)
    vault_session_id: Optional[str] = Field(default=None, max_length=64)
    record_audit: bool = Field(default=True)


class DeanonymizeRequest(BaseModel):
    vault_session_id: str = Field(..., min_length=4, max_length=64)
    text: str = Field(..., min_length=1, max_length=24000)


class SetFirewallPolicyRequest(BaseModel):
    policy: FirewallPolicy


class ProtectedChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=24000)
    policy: Optional[FirewallPolicy] = Field(default=None)
    model_slug: str = Field(default="lumo-pro")
    rehydrate_response: bool = Field(default=True)


@router.get("/status")
async def firewall_status():
    """Returns active firewall policy, threat stats, vault count, and audit ledger."""
    return prompt_firewall.get_status()


@router.post("/inspect")
async def inspect_prompt(payload: InspectPromptRequest):
    """Scans prompt for Indian DPDP/global PII, secrets, and prompt injections (100% offline-ready)."""
    result = prompt_firewall.inspect_and_protect(
        text=payload.text,
        policy=payload.policy,
        vault_session_id=payload.vault_session_id,
        record_audit=payload.record_audit,
    )
    return {"inspection": result, "status": prompt_firewall.get_status()}


@router.post("/deanonymize")
async def deanonymize_response(payload: DeanonymizeRequest):
    """Re-hydrates <PII_...> placeholders back to original values from the ephemeral vault."""
    try:
        return prompt_firewall.deanonymize_text(
            vault_session_id=payload.vault_session_id,
            text=payload.text,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/policy")
async def update_firewall_policy(payload: SetFirewallPolicyRequest):
    return prompt_firewall.set_policy(payload.policy)


@router.post("/vault/purge")
async def purge_compliance_vaults():
    cleared = prompt_firewall.purge_vaults()
    return {"purged_sessions": cleared, "status": prompt_firewall.get_status()}


@router.post("/protected/stream")
async def protected_chat_stream(payload: ProtectedChatRequest, request: Request):
    """Enforces Zero-Trust firewall before streaming sanitized prompt to self-hosted LLM."""
    request_id = request.headers.get("X-Correlation-ID") or None

    async def event_generator() -> AsyncGenerator[str, None]:
        async for evt in prompt_firewall.protected_chat_stream(
            prompt=payload.prompt,
            policy=payload.policy,
            model_slug=payload.model_slug,
            rehydrate_response=payload.rehydrate_response,
            request_id=request_id,
        ):
            if await request.is_disconnected():
                break
            event_name = evt.get("event", "message")
            data_json = json.dumps(evt.get("data", {}), ensure_ascii=False)
            yield f"event: {event_name}\ndata: {data_json}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
