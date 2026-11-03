from datetime import datetime
from typing import List, Literal, Optional
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field

# --- Workspaces & Projects ---
class WorkspaceCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)

class WorkspaceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    owner_id: UUID
    name: str
    created_at: datetime

class ProjectCreate(BaseModel):
    workspace_id: UUID
    name: str = Field(..., min_length=1, max_length=255)
    system_prompt: Optional[str] = Field(default=None, max_length=16000)

class ProjectOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    workspace_id: UUID
    name: str
    system_prompt: Optional[str]
    created_at: datetime

# --- Conversations ---
class ConversationCreate(BaseModel):
    project_id: Optional[UUID] = None
    title: str = Field(default="New Chat", max_length=255)
    model_slug: str = Field(default="lumo-7b-instruct", max_length=100)

class ConversationUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    project_id: Optional[UUID] = None
    model_slug: Optional[str] = None
    is_pinned: Optional[bool] = None
    is_archived: Optional[bool] = None

class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    user_id: UUID
    project_id: Optional[UUID]
    title: str
    model_slug: str
    is_pinned: bool
    is_archived: bool
    created_at: datetime
    updated_at: datetime

# --- Messages & Branching ---
class MessageSendRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=128000)
    parent_message_id: Optional[UUID] = Field(
        default=None,
        description="Set to the previous leaf message ID, or an earlier message ID to create a new branch.",
    )
    model_slug: Optional[str] = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1, le=32768)

class MessageEditBranchRequest(BaseModel):
    new_content: str = Field(..., min_length=1, max_length=128000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)

class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    conversation_id: UUID
    parent_message_id: Optional[UUID]
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    token_count: int
    latency_ms: Optional[int]
    created_at: datetime

class ConversationThreadOut(BaseModel):
    conversation: ConversationOut
    active_branch_messages: List[MessageOut]
    total_messages_in_tree: int

# --- Shared Conversations ---
class ShareConversationCreate(BaseModel):
    expires_in_hours: Optional[int] = Field(default=168, ge=1, le=8760)

class SharedConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    conversation_id: UUID
    share_slug: str
    expires_at: Optional[datetime]
    created_at: datetime
