from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field

# --- Developer API Key Management Schemas ---
class APIKeyCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120, examples=["Production Next.js Backend"])
    rate_limit_rpm: int = Field(default=60, ge=5, le=6000)

class APIKeyCreatedResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    name: str
    key_prefix: str
    raw_secret_key: str = Field(
        ...,
        description="Plaintext API key (lumo_sk_...). Displayed only once at creation time.",
    )
    rate_limit_rpm: int
    created_at: datetime

class APIKeyOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    user_id: UUID
    name: str
    key_prefix: str
    rate_limit_rpm: int
    last_used_at: Optional[datetime]
    revoked_at: Optional[datetime]
    created_at: datetime

# --- OpenAI-Compatible External Gateway Schemas ---
class OpenAIChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(..., min_length=1)

class OpenAIChatCompletionRequest(BaseModel):
    model: str = Field(default="lumo-7b-instruct")
    messages: List[OpenAIChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1, le=32768)
    stream: bool = Field(default=False)
    user: Optional[str] = None

class OpenAIChatChoice(BaseModel):
    index: int = 0
    message: OpenAIChatMessage
    finish_reason: Literal["stop", "length"] = "stop"

class OpenAIUsageStats(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class OpenAIChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: List[OpenAIChatChoice]
    usage: OpenAIUsageStats

# --- OpenAI-Compatible Embeddings Schemas ---
class OpenAIEmbeddingRequest(BaseModel):
    model: str = Field(default="bge-large-en-v1.5")
    input: Union[str, List[str]]

class OpenAIEmbeddingObject(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: List[float]

class OpenAIEmbeddingResponse(BaseModel):
    object: Literal["list"] = "list"
    data: List[OpenAIEmbeddingObject]
    model: str
    usage: Dict[str, int]
