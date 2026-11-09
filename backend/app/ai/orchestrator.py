import logging, time
from typing import AsyncGenerator, Dict, List, Optional, Tuple
from app.ai.client import AIInferenceClient, ai_client
from app.ai.prompt_builder import PromptBuilder, prompt_builder
from app.ai.registry import AIModelConfig, ModelRegistry, model_registry
from app.schemas.ai import InferenceGenerateRequest, InferenceMetrics

logger = logging.getLogger("lumo.ai.orchestrator")

class AIOrchestrator:
    def __init__(self, registry: ModelRegistry = model_registry, client: AIInferenceClient = ai_client, builder: PromptBuilder = prompt_builder, fallback_slug: str = "lumo-local-llama3"):
        self.registry, self.client, self.builder, self.fallback_slug = registry, client, builder, fallback_slug

    def _prepare_messages(self, req: InferenceGenerateRequest) -> List[Dict[str, str]]:
        h = [{"role": m.role, "content": m.content} for m in req.chat_history] if req.chat_history else None
        return self.builder.assemble_messages(req.prompt, h, req.rag_chunks, req.system_prompt)

    async def stream_with_fallback(self, req: InferenceGenerateRequest) -> AsyncGenerator[Dict[str, object], None]:
        m = self.registry.get_model(req.model_slug)
        th = req.thinking_level if req.thinking_level in m.allowed_thinking_modes else m.default_thinking_mode
        cap = min(req.max_tokens, m.max_output_tokens)
        allow_fb = req.allow_fallback if req.allow_fallback is not None else (not m.is_official_profile)
        msgs = self._prepare_messages(req)
        t0, t1, chunks, fb = time.perf_counter(), None, [], False

        try:
            async for d in self.client.stream_chat_completion(m, msgs, req.temperature, cap):
                if t1 is None: t1 = time.perf_counter()
                chunks.append(d)
                yield {"event": "token", "data": {"delta": d, "model": m.slug}}
        except Exception:
            if not allow_fb or m.slug == self.fallback_slug:
                raise
            fb, m = True, self.registry.get_model(self.fallback_slug)
            async for d in self.client.stream_chat_completion(m, msgs, req.temperature, min(req.max_tokens, m.max_output_tokens)):
                if t1 is None: t1 = time.perf_counter()
                chunks.append(d)
                yield {"event": "token", "data": {"delta": d, "model": m.slug}}

        dt = max(0.001, time.perf_counter() - t0)
        tot_ms = round(dt * 1000, 2)
        ttft_ms = round((t1 - t0) * 1000, 2) if t1 is not None else tot_ms
        est = max(1, len(chunks))
        metrics = InferenceMetrics(
            model_slug=m.slug, provider_type=m.provider_type, fallback_triggered=fb,
            ttft_ms=ttft_ms, total_latency_ms=tot_ms, estimated_tokens=est,
            tokens_per_second=round(est / dt, 2), max_output_tokens_budget=cap, thinking_level=th,
        )
        m_dict = metrics.model_dump() if hasattr(metrics, "model_dump") else metrics.dict()
        yield {"event": "done", "data": m_dict}

    async def generate_complete(self, req: InferenceGenerateRequest) -> Tuple[str, InferenceMetrics]:
        out, met = [], None
        async for p in self.stream_with_fallback(req):
            if p["event"] == "token": out.append(p["data"]["delta"])  # type: ignore[index]
            elif p["event"] == "done": met = InferenceMetrics(**p["data"])  # type: ignore[arg-type]
        if met is None: raise RuntimeError("Inference stream completed without metrics packet.")
        return "".join(out), met

ai_orchestrator = AIOrchestrator()
