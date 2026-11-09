from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

class ChatMessageInput(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(..., min_length=1)

class InferenceGenerateRequest(BaseModel):
    model_slug: str = Field(default="lumo-7b-instruct", examples=["lumo-pro"])
    prompt: str = Field(..., min_length=1, max_length=128000)
    chat_history: Optional[List[ChatMessageInput]] = None
    rag_chunks: Optional[List[str]] = None
    system_prompt: Optional[str] = None
    thinking_level: Literal["fast", "standard", "high"] = Field(default="fast")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1, le=32768)
    stream: bool = Field(default=True)
    allow_fallback: Optional[bool] = Field(default=None)

class InferenceMetrics(BaseModel):
    model_slug: str
    provider_type: str
    fallback_triggered: bool = False
    ttft_ms: float
    total_latency_ms: float
    estimated_tokens: int
    tokens_per_second: float
    max_output_tokens_budget: int = 2048
    thinking_level: str = "fast"

class InferenceGenerateResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    content: str
    metrics: InferenceMetrics

class AIModelOut(BaseModel):
    slug: str
    display_name: str
    provider_type: str
    context_window: int
    max_output_tokens: int = 4096
    target_lines: int = 1500
    allowed_thinking_modes: List[str] = Field(default_factory=lambda: ["fast", "standard", "high"])
    default_thinking_mode: str = "fast"
    checkpoint_mapping: str = "Qwen2.5-7B-Instruct-GGUF"
    model_version: str = "1.0.0"
    supported_tasks: List[str] = Field(default_factory=list)
    hardware_requirements: str = ""
    usage_limits: str = ""
    unlimited_product_mode: bool = False
    supports_chunk_continuation: bool = False
    is_official_profile: bool = False
    shared_checkpoint_disclosure: str = ""
    availability: Literal["READY", "BLOCKED", "MODEL NOT CONFIGURED"] = "MODEL NOT CONFIGURED"
    health_status: str = "MODEL NOT CONFIGURED"
    supports_vision: bool
    supports_tools: bool
    is_default: bool
