from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.ai.milestone2_agent import (
    browse_page,
    check_claims_against_sources,
    get_tools_status,
    web_search,
)

router = APIRouter(prefix="/chat/tools", tags=["LUMO Milestone 2 Real Agent Tools"])


class BrowseRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    max_results: int = Field(default=5, ge=1, le=10)


class VerifyClaimsRequest(BaseModel):
    draft_text: str = Field(..., min_length=1, max_length=100_000)
    sources: List[Dict[str, Any]] = Field(default_factory=list)


@router.get("/status")
async def tools_status() -> Dict[str, Any]:
    return {"ready": True, "tools": get_tools_status()}


@router.post("/browse")
async def browse_url_endpoint(payload: BrowseRequest) -> Dict[str, Any]:
    result = await browse_page(payload.url)
    if not result.get("ok") and str(result.get("error", "")).startswith("SSRF_"):
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@router.post("/search")
async def search_endpoint(payload: SearchRequest) -> Dict[str, Any]:
    return await web_search(payload.query, max_results=payload.max_results)


@router.post("/verify-claims")
async def verify_claims_endpoint(payload: VerifyClaimsRequest) -> Dict[str, Any]:
    return check_claims_against_sources(payload.draft_text, payload.sources)
