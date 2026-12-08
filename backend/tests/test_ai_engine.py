from typing import AsyncGenerator, Dict, List, Optional
import pytest

from app.ai.client import AIInferenceClient
from app.ai.orchestrator import AIOrchestrator
from app.ai.prompt_builder import PromptBuilder
from app.ai.registry import AIModelConfig, ModelRegistry
from app.ai.telemetry import HardwareTelemetry
from app.schemas.ai import InferenceGenerateRequest

def test_model_registry_lookup_and_defaults():
    reg = ModelRegistry()
    default_model = reg.get_default_model()
    assert default_model.slug == "lumo-7b-instruct"
    assert default_model.provider_type == "vllm"

    coder = reg.get_model("lumo-coder-14b")
    assert coder.context_window == 65536

    with pytest.raises(ValueError, match="not found in registry"):
        reg.get_model("non-existent-model")

def test_prompt_builder_with_rag_and_history():
    builder = PromptBuilder()
    messages = builder.assemble_messages(
        user_message="Explain how HNSW indexing works.",
        chat_history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
        rag_chunks=["HNSW builds hierarchical navigable small world graphs."],
    )
    assert len(messages) == 4
    assert messages[0]["role"] == "system"
    assert "HNSW builds hierarchical" in messages[-1]["content"]
    assert "Explain how HNSW indexing works." in messages[-1]["content"]

def test_hardware_telemetry_graceful_structure():
    telemetry = HardwareTelemetry()
    report = telemetry.get_gpu_telemetry()
    assert "gpu_detected" in report
    assert isinstance(report["gpu_detected"], bool)

@pytest.mark.asyncio
async def test_orchestrator_fallback_on_primary_failure():
    class MockFailingPrimaryClient(AIInferenceClient):
        async def stream_chat_completion(
            self,
            model_config: AIModelConfig,
            messages: List[Dict[str, str]],
            temperature: float = 0.7,
            max_tokens: int = 2048,
            stop_sequences: Optional[List[str]] = None,
        ) -> AsyncGenerator[str, None]:
            if model_config.provider_type == "vllm":
                raise RuntimeError("Simulated vLLM connection refused")
            for token in ["Hello", " from", " fallback!"]:
                yield token

    orchestrator = AIOrchestrator(client=MockFailingPrimaryClient())
    req = InferenceGenerateRequest(
        model_slug="lumo-7b-instruct",
        prompt="Test fallback",
    )

    text, metrics = await orchestrator.generate_complete(req)
    assert text == "Hello from fallback!"
    assert metrics.fallback_triggered is True
    assert metrics.model_slug == "lumo-local-llama3"
    assert metrics.provider_type == "ollama"
