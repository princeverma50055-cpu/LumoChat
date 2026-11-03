import logging
import time
from typing import AsyncGenerator, Dict, List, Optional, Tuple

from app.ai.client import AIInferenceClient, ai_client
from app.ai.prompt_builder import PromptBuilder, prompt_builder
from app.ai.registry import AIModelConfig, ModelRegistry, model_registry
from app.schemas.ai import InferenceGenerateRequest, InferenceMetrics

logger = logging.getLogger("lumo.ai.orchestrator")

class AIOrchestrator:
    def __init__(
        self,
        registry: ModelRegistry = model_registry,
        client: AIInferenceClient = ai_client,
        builder: PromptBuilder = prompt_builder,
        fallback_slug: str = "lumo-local-llama3",
    ):
        self.registry = registry
        self.client = client
        self.builder = builder
        self.fallback_slug = fallback_slug

    def _prepare_messages(self, req: InferenceGenerateRequest) -> List[Dict[str, str]]:
        history_dicts = (
            [{"role": m.role, "content": m.content} for m in req.chat_history]
            if req.chat_history
            else None
        )
        return self.builder.assemble_messages(
            user_message=req.prompt,
            chat_history=history_dicts,
            rag_chunks=req.rag_chunks,
            custom_system_prompt=req.system_prompt,
        )

    async def stream_with_fallback(
        self, req: InferenceGenerateRequest
    ) -> AsyncGenerator[Dict[str, object], None]:
        """Yields structured SSE event dicts: token deltas followed by final metrics."""
        primary_model = self.registry.get_model(req.model_slug)
        messages = self._prepare_messages(req)

        start_time = time.perf_counter()
        first_token_time: Optional[float] = None
        token_chunks: List[str] = []
        active_model: AIModelConfig = primary_model
        fallback_triggered = False

        try:
            async for delta in self.client.stream_chat_completion(
                model_config=primary_model,
                messages=messages,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            ):
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                token_chunks.append(delta)
                yield {"event": "token", "data": {"delta": delta, "model": active_model.slug}}
        except Exception as primary_exc:
            if primary_model.slug == self.fallback_slug:
                raise
            logger.warning(
                f"Primary model '{primary_model.slug}' failed ({primary_exc}). "
                f"Routing to fallback '{self.fallback_slug}'."
            )
            fallback_triggered = True
            active_model = self.registry.get_model(self.fallback_slug)

            async for delta in self.client.stream_chat_completion(
                model_config=active_model,
                messages=messages,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            ):
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                token_chunks.append(delta)
                yield {"event": "token", "data": {"delta": delta, "model": active_model.slug}}

        end_time = time.perf_counter()
        total_ms = round((end_time - start_time) * 1000, 2)
        ttft_ms = (
            round((first_token_time - start_time) * 1000, 2)
            if first_token_time is not None
            else total_ms
        )
        est_tokens = max(1, len(token_chunks))
        tps = round(est_tokens / max(0.001, (end_time - start_time)), 2)

        metrics = InferenceMetrics(
            model_slug=active_model.slug,
            provider_type=active_model.provider_type,
            fallback_triggered=fallback_triggered,
            ttft_ms=ttft_ms,
            total_latency_ms=total_ms,
            estimated_tokens=est_tokens,
            tokens_per_second=tps,
        )
        yield {"event": "done", "data": metrics.model_dump()}

    async def generate_complete(
        self, req: InferenceGenerateRequest
    ) -> Tuple[str, InferenceMetrics]:
        full_text: List[str] = []
        final_metrics: Optional[InferenceMetrics] = None

        async for packet in self.stream_with_fallback(req):
            if packet["event"] == "token":
                full_text.append(packet["data"]["delta"])  # type: ignore[index]
            elif packet["event"] == "done":
                final_metrics = InferenceMetrics(**packet["data"])  # type: ignore[arg-type]

        if final_metrics is None:
            raise RuntimeError("Inference stream completed without metrics packet.")

        return "".join(full_text), final_metrics

ai_orchestrator = AIOrchestrator()
