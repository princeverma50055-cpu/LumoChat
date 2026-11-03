from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

class ChatMessageInput(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(..., min_length=1)

class InferenceGenerateRequest(BaseModel):
    model_slug: str = Field(default="lumo-7b-instruct", examples=["lumo-7b-instruct"])
    prompt: str = Field(..., min_length=1, max_length=128000)
    chat_history: Optional[List[ChatMessageInput]] = None
    rag_chunks: Optional[List[str]] = None
    system_prompt: Optional[str] = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1, le=32768)
    stream: bool = Field(default=True)

class InferenceMetrics(BaseModel):
    model_slug: str
    provider_type: str
    fallback_triggered: bool = False
    ttft_ms: float = Field(..., description="Time to first token in milliseconds")
    total_latency_ms: float
    estimated_tokens: int
    tokens_per_second: float

class InferenceGenerateResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    content: str
    metrics: InferenceMetrics

class AIModelOut(BaseModel):
    slug: str
    display_name: str
    provider_type: str
    context_window: int
    supports_vision: bool
    supports_tools: bool
    is_default: bool
