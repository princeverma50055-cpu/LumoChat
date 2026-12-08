from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class ChatMessageInput(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(..., min_length=1)


class InferenceGenerateRequest(BaseModel):
    model_slug: str = Field(default="lumo-pro", examples=["lumo-pro"])
    prompt: str = Field(..., min_length=1, max_length=128000)
    chat_history: Optional[List[ChatMessageInput]] = None
    rag_chunks: Optional[List[str]] = None
    system_prompt: Optional[str] = None
    thinking_level: Literal["fast", "standard", "high"] = Field(default="standard")
    enable_thinking: Optional[bool] = Field(default=None)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=131072)
    stream: bool = Field(default=True)
    allow_fallback: Optional[bool] = Field(default=None)


class InferenceMetrics(BaseModel):
    model_slug: str
    provider_type: str
    upstream_model: str = ""
    fallback_triggered: bool = False
    ttft_ms: float
    total_latency_ms: float
    estimated_tokens: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    tokens_per_second: float
    max_output_tokens_budget: Optional[int] = None
    thinking_level: str = "standard"
    finish_reason: str = "stop"
    continuation_count: int = 0


class InferenceGenerateResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    content: str
    reasoning_content: str = ""
    metrics: InferenceMetrics


class AIModelOut(BaseModel):
    slug: str
    display_name: str
    provider_type: str
    upstream_model_id: str = "nvidia/nemotron-3-ultra-550b-a55b"
    context_window: int
    max_output_tokens: int = 4096
    enforce_tier_output_cap: bool = True
    target_lines: int = 1500
    allowed_thinking_modes: List[str] = Field(default_factory=lambda: ["fast", "standard", "high"])
    default_thinking_mode: str = "standard"
    checkpoint_mapping: str = "nvidia/nemotron-3-ultra-550b-a55b"
    model_version: str = "3.0-ultra"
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
