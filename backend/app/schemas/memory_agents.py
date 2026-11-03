from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field

# --- LUMO MEMORY Schemas ---
class MemoryCreateRequest(BaseModel):
    memory_text: str = Field(..., min_length=3, max_length=4000)
    importance_score: float = Field(default=0.6, ge=0.0, le=1.0)

class MemoryUpdateRequest(BaseModel):
    memory_text: Optional[str] = Field(default=None, min_length=3, max_length=4000)
    importance_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)

class MemoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    user_id: UUID
    memory_text: str
    importance_score: float
    created_at: datetime

class MemoryRecallRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_similarity: float = Field(default=0.20, ge=0.0, le=1.0)

class MemoryRecallHit(BaseModel):
    id: UUID
    memory_text: str
    importance_score: float
    cosine_similarity: float
    hybrid_rank_score: float = Field(..., description="0.75 * similarity + 0.25 * importance")
    created_at: datetime

class MemoryRecallResponse(BaseModel):
    query: str
    hits: List[MemoryRecallHit]

class MemoryAutoExtractRequest(BaseModel):
    user_message: str = Field(..., min_length=3, max_length=8000)
    assistant_reply: Optional[str] = Field(default=None, max_length=8000)

# --- LUMO AGENTS & TOOLS Schemas ---
AllowedToolName = Literal[
    "web_search",
    "python_sandbox",
    "library_rag",
    "memory_recall",
    "calculator",
]

class AgentToolConfigInput(BaseModel):
    tool_name: AllowedToolName
    tool_config_json: Dict[str, Any] = Field(default_factory=dict)

class AgentToolOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    agent_id: UUID
    tool_name: str
    tool_config_json: Dict[str, Any]
    created_at: datetime

class AgentCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    description: Optional[str] = Field(default=None, max_length=2000)
    system_instructions: str = Field(..., min_length=5, max_length=16000)
    model_slug: str = Field(default="lumo-7b-instruct", max_length=100)
    tools: List[AgentToolConfigInput] = Field(default_factory=list)

class AgentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    creator_id: UUID
    name: str
    description: Optional[str]
    system_instructions: str
    model_slug: str
    tools: List[AgentToolOut] = Field(default_factory=list)
    created_at: datetime

# --- AGENT RUNS & REACT STEPS Schemas ---
class ReActStepTrace(BaseModel):
    step_number: int
    thought: str
    action: Optional[str] = None
    action_input: Optional[str] = None
    observation: Optional[str] = None
    final_answer: Optional[str] = None
    latency_ms: int = 0

class AgentRunCreateRequest(BaseModel):
    goal: str = Field(..., min_length=2, max_length=8000)
    max_iterations: int = Field(default=4, ge=1, le=8)
    library_ids: Optional[List[UUID]] = None

class AgentRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    agent_id: UUID
    user_id: UUID
    status: Literal["running", "completed", "failed"]
    steps_json: List[Dict[str, Any]]
    final_output: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None
