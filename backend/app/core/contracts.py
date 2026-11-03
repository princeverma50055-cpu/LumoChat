"""
LUMO Canonical Service Contracts & Typed Interfaces (Stage 3)
Enforces strict service boundaries, error codes, and data structures across:
- Self-Hosted Inference Engine
- AI Brain & Reasoning Engine
- Memory Intelligence & Privacy
- Knowledge Engine & Hybrid Retrieval
- Autonomous Agents & Permission System
- Multimodal Intelligence
- AI Security Guardrails
- AI Observability & Evaluation
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, AsyncIterator, Dict, List, Optional, Protocol, runtime_checkable
from pydantic import BaseModel, Field


class LumoErrorCode(str, Enum):
    """Non-negotiable transparent error codes (Section 6, 7, 8, 9)."""
    MODEL_NOT_CONFIGURED = "MODEL_NOT_CONFIGURED"
    AI_SERVICE_UNAVAILABLE = "AI_SERVICE_UNAVAILABLE"
    SEARCH_UNAVAILABLE = "SEARCH_UNAVAILABLE"
    MULTIMODAL_NOT_CONFIGURED = "MULTIMODAL_NOT_CONFIGURED"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    HUMAN_APPROVAL_REQUIRED = "HUMAN_APPROVAL_REQUIRED"
    SECURITY_VIOLATION_BLOCKED = "SECURITY_VIOLATION_BLOCKED"
    MEMORY_DISABLED_BY_USER = "MEMORY_DISABLED_BY_USER"
    RATE_LIMIT_EXCEEDED = "RATE_LIMIT_EXCEEDED"
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"


class InferenceBackendType(str, Enum):
    """Supported self-hosted inference runtimes (Section 6). External hosted APIs are forbidden."""
    LLAMA_CPP = "llama.cpp"
    VLLM = "vllm"
    OLLAMA_LOCAL = "ollama"
    UNCONFIGURED = "unconfigured"


FORBIDDEN_EXTERNAL_HOSTS = frozenset({
    "api.openai.com",
    "generativelanguage.googleapis.com",
    "api.anthropic.com",
    "api.groq.com",
    "openrouter.ai",
    "api.together.xyz",
    "api.cohere.ai",
    "api.mistral.ai",
})


class ServiceErrorResult(BaseModel):
    error_code: LumoErrorCode
    message: str
    retryable: bool = False
    details: Dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class SecurityScanResult(BaseModel):
    allowed: bool
    risk_score: float = Field(ge=0.0, le=1.0, default=0.0)
    prompt_injection_detected: bool = False
    jailbreak_detected: bool = False
    pii_detected: List[str] = Field(default_factory=list)
    toxic_content_detected: bool = False
    data_leakage_detected: bool = False
    sanitized_text: str = ""
    blocked_reason: Optional[str] = None


class BrainReasoningOutput(BaseModel):
    plan_steps: List[str] = Field(default_factory=list)
    logical_consistency_passed: bool = True
    verified: bool = True
    confidence_score: float = Field(ge=0.0, le=1.0, default=0.85)
    uncertainty_flags: List[str] = Field(default_factory=list)
    concise_explanation: str = ""
    recommended_tools: List[str] = Field(default_factory=list)


class MemoryConsentContext(BaseModel):
    user_id: str
    memory_enabled: bool = True
    consent_granted: bool = False
    retention_days: int = 90
    allow_training_use: bool = False  # Always False unless explicit opt-in (Rule 14)


class MemoryRecordContract(BaseModel):
    memory_id: str
    user_id: str
    memory_type: str  # episodic | semantic | procedural | working
    content: str
    importance_score: float = Field(ge=0.0, le=1.0, default=0.5)
    decay_factor: float = Field(ge=0.0, le=1.0, default=1.0)
    provenance_source: str = "conversation"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class SourceCitationContract(BaseModel):
    source_id: str
    title: str
    url_or_path: str
    snippet: str
    reliability_score: float = Field(ge=0.0, le=1.0, default=0.8)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    is_verified_fact: bool = True


class KnowledgeRetrievalResult(BaseModel):
    query: str
    citations: List[SourceCitationContract] = Field(default_factory=list)
    contradictions_detected: List[str] = Field(default_factory=list)
    entities: List[str] = Field(default_factory=list)
    relations: List[Dict[str, str]] = Field(default_factory=list)


class InferenceRequestContract(BaseModel):
    request_id: str
    model_id: str
    messages: List[Dict[str, str]]
    max_tokens: int = Field(default=1024, ge=1, le=32768)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    stream: bool = False
    stop_sequences: List[str] = Field(default_factory=list)
    timeout_seconds: float = 60.0


class InferenceResponseContract(BaseModel):
    request_id: str
    model_id: str
    backend: InferenceBackendType
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    ttft_ms: float = 0.0
    latency_ms: float = 0.0
    tokens_per_second: float = 0.0
    finish_reason: str = "stop"
    error: Optional[ServiceErrorResult] = None


class AgentToolPermissionContract(BaseModel):
    user_id: str
    tool_name: str
    allowed_scopes: List[str] = Field(default_factory=list)
    requires_human_approval: bool = False
    approved_by_human: bool = False
    timeout_seconds: int = 30


@runtime_checkable
class SelfHostedInferenceProvider(Protocol):
    """Protocol implemented by LUMO's self-hosted inference client (`llama.cpp` / `vLLM` / `Ollama`)."""
    def check_health(self) -> Dict[str, Any]: ...
    def generate(self, request: InferenceRequestContract) -> InferenceResponseContract: ...
    def stream_generate(self, request: InferenceRequestContract) -> AsyncIterator[str]: ...
