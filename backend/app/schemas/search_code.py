from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field

# --- LUMO SEARCH Schemas ---
class WebSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    max_results: int = Field(default=6, ge=1, le=15)
    scrape_top_n: int = Field(default=3, ge=0, le=6)
    synthesize_answer: bool = Field(default=True)
    model_slug: str = Field(default="lumo-7b-instruct")

class SearchResultItem(BaseModel):
    index: int
    title: str
    url: str
    snippet: str
    extracted_content: Optional[str] = None
    source_engine: str = "searxng"

class WebSearchResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    search_id: UUID
    query_text: str
    synthesized_answer: Optional[str] = None
    results: List[SearchResultItem]
    latency_ms: int
    created_at: datetime

class SearchQueryHistoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    user_id: UUID
    query_text: str
    results_json: List[Dict[str, Any]]
    created_at: datetime

# --- LUMO CODE Schemas ---
SupportedLanguage = Literal["python", "javascript", "bash"]

class CodeExecutionRequest(BaseModel):
    language: SupportedLanguage = Field(default="python")
    source_code: str = Field(..., min_length=1, max_length=64000)
    stdin: Optional[str] = Field(default=None, max_length=16000)
    timeout_seconds: float = Field(default=5.0, ge=0.5, le=15.0)

class CodeAssistRequest(BaseModel):
    language: SupportedLanguage = Field(default="python")
    prompt: str = Field(..., min_length=2, max_length=16000)
    existing_code: Optional[str] = Field(default=None, max_length=64000)
    auto_execute: bool = Field(default=False)

class CodeSandboxOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    user_id: UUID
    language: str
    source_code: str
    stdout: Optional[str]
    stderr: Optional[str]
    exit_code: Optional[int]
    execution_ms: int = 0
    timed_out: bool = False
    created_at: datetime


class SandboxExecutionResult(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    language: str
    stdout: str
    stderr: str
    exit_code: int
    execution_ms: int
    timed_out: bool = False
