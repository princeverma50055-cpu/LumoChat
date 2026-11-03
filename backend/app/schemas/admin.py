from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field

UserRoleLiteral = Literal["user", "admin", "owner"]

# --- User Moderation Schemas ---
class AdminUserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    email: str
    role: str
    is_active: bool
    is_verified: bool
    created_at: datetime
    updated_at: datetime

class AdminUserModerationRequest(BaseModel):
    is_active: Optional[bool] = None
    role: Optional[UserRoleLiteral] = None
    revoke_all_sessions: bool = Field(
        default=False,
        description="When true, immediately revokes all active HTTP-only sessions for this user.",
    )

# --- Immutable Audit Log Schemas ---
class AdminAuditLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    user_id: Optional[UUID] = None
    action: str
    resource_type: str
    resource_id: Optional[str] = None
    metadata_json: Dict[str, Any] = Field(default_factory=dict)
    ip_address: Optional[str] = None
    created_at: datetime

# --- AI Model & Provider Runtime Management Schemas ---
class AdminModelProviderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    name: str
    provider_type: str
    base_url: str
    is_enabled: bool
    created_at: datetime

class AdminModelProviderToggleRequest(BaseModel):
    is_enabled: bool
    base_url: Optional[str] = Field(default=None, min_length=8, max_length=512)

class AdminAIModelOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    provider_id: UUID
    slug: str
    display_name: str
    context_window: int
    supports_vision: bool
    supports_tools: bool
    is_default: bool
    created_at: datetime

class AdminAIModelUpdateRequest(BaseModel):
    context_window: Optional[int] = Field(default=None, ge=2048, le=2097152)
    supports_vision: Optional[bool] = None
    supports_tools: Optional[bool] = None
    is_default: Optional[bool] = None

# --- System & Operations Telemetry ---
class AdminOperationsSummaryOut(BaseModel):
    total_tenants: int
    total_users: int
    active_users: int
    total_conversations: int
    total_messages: int
    total_tokens_processed: int
    total_documents_indexed: int
    total_active_api_keys: int
    active_paid_subscriptions: int
    total_revenue_inr_paise: int
    enabled_model_providers: int
    registered_ai_models: int
    gpu_telemetry: Dict[str, Any]
    database_status: Literal["healthy", "degraded"] = "healthy"
