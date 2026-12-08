from __future__ import annotations

import inspect
import logging
import time
import uuid
from typing import AsyncGenerator, Dict, List, Optional, Tuple

from app.ai.client import AIInferenceClient, ai_client
from app.ai.prompt_builder import PromptBuilder, prompt_builder
from app.ai.registry import AIModelConfig, ModelRegistry, model_registry
from app.schemas.ai import InferenceGenerateRequest, InferenceMetrics

logger = logging.getLogger("lumo.ai.orchestrator")

TIER_SYSTEM_DIRECTIVES: Dict[int, str] = {
    1: "Operating as LUMO Lite: prioritize speed, clarity, and direct concise answers.",
    2: "Operating as LUMO Pro: balance clarity with structured explanations, working code, and practical examples.",
    3: "Operating as LUMO Pro Ultra: analyze architecture, trade-offs, edge cases, and structured comparisons.",
    4: "Operating as Argon Ultra (Flagship): deliver exhaustive, production-ready engineering and research precision.",
}


class AIOrchestrator:
    def __init__(
        self,
        registry: ModelRegistry = model_registry,
        client: AIInferenceClient = ai_client,
        builder: PromptBuilder = prompt_builder,
        fallback_slug: str = "lumo-local-llama3",
    ) -> None:
        self.registry = registry
        self.client = client
        self.builder = builder
        self.fallback_slug = fallback_slug

    def _build_effective_system_prompt(
        self,
        model: AIModelConfig,
        thinking_level: str,
        custom_system_prompt: Optional[str],
    ) -> str:
        tier_directive = TIER_SYSTEM_DIRECTIVES.get(
            getattr(model, "power_tier", 2),
            TIER_SYSTEM_DIRECTIVES[2],
        )
        parts = [
            f"You are LUMO AI ({model.display_name}), an independent self-hosted AI platform.",
            tier_directive,
            f"Reasoning mode: {thinking_level.upper()}. Never expose internal chain-of-thought.",
        ]
        if custom_system_prompt and custom_system_prompt.strip():
            parts.append(custom_system_prompt.strip())
        return "\n\n".join(parts)

    def _trim_history_for_context(
        self,
        history: Optional[List[Dict[str, str]]],
        context_window: int,
    ) -> Optional[List[Dict[str, str]]]:
        if not history:
            return None
        # Reserve ~45% of context window characters for history (approx 4 chars/token)
        max_history_chars = max(4000, int(context_window * 4 * 0.45))
        kept: List[Dict[str, str]] = []
        used_chars = 0
        for msg in reversed(history):
            content = str(msg.get("content") or "")
            if used_chars + len(content) > max_history_chars and kept:
                break
            kept.append({"role": str(msg.get("role") or "user"), "content": content})
            used_chars += len(content)
        kept.reverse()
        return kept

    def _prepare_messages(
        self,
        req: InferenceGenerateRequest,
        model: Optional[AIModelConfig] = None,
        thinking_level: str = "balanced",
    ) -> List[Dict[str, str]]:
        raw_history = (
            [{"role": m.role, "content": m.content} for m in req.chat_history]
            if req.chat_history
            else None
        )
        ctx_window = getattr(model, "context_window", 32768) if model else 32768
        trimmed_history = self._trim_history_for_context(raw_history, ctx_window)
        system_prompt = (
            self._build_effective_system_prompt(model, thinking_level, req.system_prompt)
            if model is not None
            else req.system_prompt
        )
        return self.builder.assemble_messages(
            req.prompt,
            trimmed_history,
            req.rag_chunks,
            system_prompt,
        )

    def cancel_request(self, request_id: str) -> bool:
        return self.client.cancel_request(request_id)

    async def stream_with_fallback(
        self,
        req: InferenceGenerateRequest,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, object], None]:
        req_id = request_id or f"orch-{uuid.uuid4().hex[:12]}"
        model = self.registry.get_model(req.model_slug)
        thinking = (
            req.thinking_level
            if req.thinking_level in model.allowed_thinking_modes
            else model.default_thinking_mode
        )
        token_cap = model.resolve_max_tokens(req.max_tokens)
        allow_fallback = (
            req.allow_fallback
            if req.allow_fallback is not None
            else (not model.is_official_profile)
        )
        msgs = self._prepare_messages(req, model=model, thinking_level=thinking)

        t0 = time.perf_counter()
        t1: Optional[float] = None
        chunks: List[str] = []
        fallback_triggered = False

        try:
            async for delta in self.client.stream_chat_completion(
                model,
                msgs,
                temperature=req.temperature if req.temperature is not None else getattr(model, 'default_temperature', 1.0),
                max_tokens=token_cap,
                **({'request_id': req_id} if 'request_id' in inspect.signature(self.client.stream_chat_completion).parameters else {}),
            ):
                if t1 is None:
                    t1 = time.perf_counter()
                chunks.append(delta)
                yield {
                    "event": "token",
                    "data": {"delta": delta, "model": model.slug, "request_id": req_id},
                }
        except Exception as exc:
            logger.warning(
                "Primary model '%s' failed (req=%s): %s",
                model.slug,
                req_id,
                exc,
            )
            if not allow_fallback or model.slug == self.fallback_slug:
                raise

            fallback_triggered = True
            model = self.registry.get_model(self.fallback_slug)
            fallback_cap = model.resolve_max_tokens(req.max_tokens)
            fallback_msgs = self._prepare_messages(req, model=model, thinking_level=thinking)

            async for delta in self.client.stream_chat_completion(
                model,
                fallback_msgs,
                temperature=req.temperature if req.temperature is not None else getattr(model, 'default_temperature', 1.0),
                max_tokens=fallback_cap,
                **({'request_id': req_id} if 'request_id' in inspect.signature(self.client.stream_chat_completion).parameters else {}),
            ):
                if t1 is None:
                    t1 = time.perf_counter()
                chunks.append(delta)
                yield {
                    "event": "token",
                    "data": {"delta": delta, "model": model.slug, "request_id": req_id},
                }

        dt = max(0.001, time.perf_counter() - t0)
        tot_ms = round(dt * 1000.0, 2)
        ttft_ms = round((t1 - t0) * 1000.0, 2) if t1 is not None else tot_ms
        full_text = "".join(chunks)
        est_tokens = max(1, len(full_text) // 4) if full_text else max(1, len(chunks))

        metrics = InferenceMetrics(
            model_slug=model.slug,
            provider_type=model.provider_type,
            fallback_triggered=fallback_triggered,
            ttft_ms=ttft_ms,
            total_latency_ms=tot_ms,
            estimated_tokens=est_tokens,
            tokens_per_second=round(est_tokens / dt, 2),
            max_output_tokens_budget=token_cap,
            thinking_level=thinking,
        )
        m_dict = metrics.model_dump() if hasattr(metrics, "model_dump") else metrics.dict()
        yield {"event": "done", "data": m_dict}

    async def generate_complete(
        self,
        req: InferenceGenerateRequest,
        request_id: Optional[str] = None,
    ) -> Tuple[str, InferenceMetrics]:
        out: List[str] = []
        met: Optional[InferenceMetrics] = None
        async for packet in self.stream_with_fallback(req, request_id=request_id):
            if packet["event"] == "token":
                out.append(packet["data"]["delta"])  # type: ignore[index]
            elif packet["event"] == "done":
                met = InferenceMetrics(**packet["data"])  # type: ignore[arg-type]
        if met is None:
            raise RuntimeError("Inference stream completed without metrics packet.")
        return "".join(out), met


ai_orchestrator = AIOrchestrator()
