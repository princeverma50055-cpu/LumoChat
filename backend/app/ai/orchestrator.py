from __future__ import annotations

import asyncio
import inspect
import logging
import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from app.ai.client import AIInferenceClient, ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.long_form import ArgonContinuationController
from app.ai.prompt_builder import PromptBuilder, prompt_builder
from app.ai.registry import AIModelConfig, ModelRegistry, model_registry
from app.ai.router import LumoModelRouter, lumo_router
from app.schemas.ai import InferenceGenerateRequest, InferenceMetrics

logger = logging.getLogger("lumo.ai.orchestrator")

TIER_SYSTEM_DIRECTIVES: Dict[int, str] = {
    1: "Operating as LUMO Lite: prioritize speed, clarity, and direct concise answers (max 512 tokens).",
    2: "Operating as LUMO Pro: balance clarity with structured explanations, debugging, and working code (max 4,096 tokens).",
    3: "Operating as LUMO Pro Ultra: deliver deep multi-step reasoning, architecture, and large code generation (max 16,384 tokens).",
    4: "Operating as LUMO Argon Ultra (Flagship): deliver exhaustive, production-ready engineering and long-form precision without artificial truncation.",
}


class AIOrchestrator:
    def __init__(
        self,
        registry: ModelRegistry = model_registry,
        client: AIInferenceClient = ai_client,
        builder: PromptBuilder = prompt_builder,
        router: LumoModelRouter = lumo_router,
        fallback_slug: str = "lumo-local-llama3",
        max_argon_continuations: Optional[int] = None,
    ) -> None:
        self.registry = registry
        self.client = client
        self.builder = builder
        self.router = router
        self.fallback_slug = fallback_slug
        self.max_argon_continuations = max_argon_continuations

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
            f"You are LUMO AI ({model.display_name}), powered by ProjectX Hub.",
            tier_directive,
            f"Reasoning mode: {thinking_level.upper()}. Keep internal reasoning separate from the final user answer.",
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
        thinking_level: str = "standard",
    ) -> List[Dict[str, str]]:
        raw_history = (
            [{"role": m.role, "content": m.content} for m in req.chat_history]
            if req.chat_history
            else None
        )
        ctx_window = getattr(model, "context_window", 131072) if model else 131072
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

    def _uses_custom_legacy_stream(self) -> bool:
        cls = type(self.client)
        overrode_compat = cls.stream_chat_completion is not AIInferenceClient.stream_chat_completion
        overrode_events = cls.stream_chat_events is not AIInferenceClient.stream_chat_events
        return overrode_compat and not overrode_events

    async def _stream_single_turn(
        self,
        model: AIModelConfig,
        messages: List[Dict[str, str]],
        temperature: float,
        top_p: float,
        max_tokens: Optional[int],
        enable_thinking: bool,
        req_id: str,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        if self._uses_custom_legacy_stream():
            params = inspect.signature(self.client.stream_chat_completion).parameters
            extra_kw: Dict[str, Any] = {}
            if "request_id" in params:
                extra_kw["request_id"] = req_id
            async for delta in self.client.stream_chat_completion(
                model,
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **extra_kw,
            ):
                if delta:
                    yield {"type": "content", "delta": delta}
            yield {
                "type": "finish",
                "finish_reason": "stop",
                "usage": {},
                "upstream_model": model.resolve_upstream_model(),
            }
            return

        async for evt in self.client.stream_chat_events(
            model_config=model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            request_id=req_id,
        ):
            yield evt

    async def stream_with_fallback(
        self,
        req: InferenceGenerateRequest,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, object], None]:
        req_id = request_id or f"orch-{uuid.uuid4().hex[:12]}"
        clean_slug = (req.model_slug or "").strip().lower()
        if clean_slug in ("", "auto"):
            route_dec = self.router.route(
                prompt=req.prompt,
                requested_model="auto",
                requested_thinking=req.thinking_level,
                requested_max_tokens=req.max_tokens,
            )
            model = self.registry.get_model(route_dec.model_slug)
        else:
            model = self.registry.get_model(req.model_slug)

        thinking = self.registry.resolve_thinking_mode(model.slug, req.thinking_level)
        token_cap = model.resolve_max_tokens(req.max_tokens)
        resolved_temp = (
            float(req.temperature)
            if req.temperature is not None
            else float(getattr(model, "default_temperature", 1.0))
        )
        resolved_top_p = (
            float(req.top_p)
            if req.top_p is not None
            else float(getattr(model, "default_top_p", 0.95))
        )
        enable_thinking = (
            bool(req.enable_thinking)
            if req.enable_thinking is not None
            else bool(getattr(model, "enable_thinking", True))
        )
        allow_fallback = (
            req.allow_fallback
            if req.allow_fallback is not None
            else (not model.is_official_profile)
        )
        base_msgs = self._prepare_messages(req, model=model, thinking_level=thinking)

        t0 = time.perf_counter()
        t1: Optional[float] = None
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        fallback_triggered = False
        prompt_tokens_total = 0
        completion_tokens_total = 0
        finish_reason = "stop"
        upstream_model = model.resolve_upstream_model()
        continuation_count = 0

        supports_argon_cont = bool(
            getattr(model, "unlimited_product_mode", False)
            and getattr(model, "supports_chunk_continuation", False)
        )
        cont_ctrl = ArgonContinuationController(
            context_window_tokens=model.context_window,
            max_continuations=self.max_argon_continuations,
        )

        async def _run_model_stream(
            active_model: AIModelConfig,
            active_messages: List[Dict[str, str]],
            active_cap: Optional[int],
            part_idx: int,
        ) -> AsyncGenerator[Tuple[str, Any], None]:
            think_filter = ThinkTagStreamFilter()
            part_buf: List[str] = []
            part_finish = "stop"
            part_usage: Dict[str, Any] = {}
            part_upstream = active_model.resolve_upstream_model()

            async for evt in self._stream_single_turn(
                model=active_model,
                messages=active_messages,
                temperature=resolved_temp,
                top_p=resolved_top_p,
                max_tokens=active_cap,
                enable_thinking=enable_thinking,
                req_id=req_id,
            ):
                etype = evt.get("type")
                if etype == "reasoning":
                    r_delta = str(evt.get("delta") or "")
                    if r_delta:
                        yield ("reasoning", r_delta)
                elif etype == "content":
                    raw_delta = str(evt.get("delta") or "")
                    if raw_delta:
                        clean_delta = think_filter.feed(raw_delta)
                        if clean_delta:
                            part_buf.append(clean_delta)
                            if part_idx == 0:
                                yield ("token", clean_delta)
                elif etype == "finish":
                    part_finish = str(evt.get("finish_reason") or "stop")
                    part_usage = evt.get("usage") or {}
                    part_upstream = str(evt.get("upstream_model") or part_upstream)

            tail = think_filter.flush()
            if tail:
                part_buf.append(tail)
                if part_idx == 0:
                    yield ("token", tail)

            yield ("part_done", ("".join(part_buf), part_finish, part_usage, part_upstream))

        try:
            current_msgs = base_msgs
            part_idx = 0
            while True:
                part_text = ""
                async for kind, payload_val in _run_model_stream(
                    model, current_msgs, token_cap, part_idx
                ):
                    if kind == "reasoning":
                        reasoning_parts.append(payload_val)
                        yield {
                            "event": "reasoning",
                            "data": {
                                "delta": payload_val,
                                "model": model.resolve_upstream_model(),
                                "request_id": req_id,
                                "part": part_idx + 1,
                            },
                        }
                    elif kind == "token":
                        if t1 is None:
                            t1 = time.perf_counter()
                        content_parts.append(payload_val)
                        yield {
                            "event": "token",
                            "data": {
                                "delta": payload_val,
                                "model": model.resolve_upstream_model(),
                                "request_id": req_id,
                                "part": part_idx + 1,
                            },
                        }
                    elif kind == "part_done":
                        raw_part, part_finish, part_usage, part_upstream = payload_val
                        finish_reason = part_finish
                        upstream_model = part_upstream
                        prompt_tokens_total += int(part_usage.get("prompt_tokens") or 0)
                        completion_tokens_total += int(part_usage.get("completion_tokens") or 0)

                        if part_idx == 0:
                            part_text = raw_part
                        else:
                            accumulated = "".join(content_parts)
                            clean_cont = cont_ctrl.sanitize_next_part(accumulated, raw_part)
                            part_text = clean_cont
                            if clean_cont:
                                if t1 is None:
                                    t1 = time.perf_counter()
                                content_parts.append(clean_cont)
                                yield {
                                    "event": "token",
                                    "data": {
                                        "delta": clean_cont,
                                        "model": model.resolve_upstream_model(),
                                        "request_id": req_id,
                                        "part": part_idx + 1,
                                    },
                                }

                if not supports_argon_cont:
                    break

                should_cont, next_status = cont_ctrl.should_continue(
                    finish_reason=finish_reason,
                    continuation_index=continuation_count,
                    last_part_chars=len(part_text.strip()),
                    cancelled=self.client.is_cancelled(req_id),
                )
                if not should_cont:
                    if next_status in ("continuation_limit", "cancelled"):
                        finish_reason = next_status
                    break

                continuation_count += 1
                part_idx += 1
                yield {
                    "event": "continuation",
                    "data": {
                        "request_id": req_id,
                        "model": model.resolve_upstream_model(),
                        "part": part_idx + 1,
                        "max_parts": cont_ctrl.max_continuations + 1,
                        "reason": "length_truncated",
                    },
                }
                current_msgs = cont_ctrl.build_continuation_messages(
                    base_messages=base_msgs,
                    accumulated_text="".join(content_parts),
                    part_number=part_idx + 1,
                )

        except asyncio.CancelledError:
            self.client.cancel_request(req_id)
            raise
        except Exception as exc:
            logger.warning("Primary model '%s' failed (req=%s): %s", model.slug, req_id, exc)
            if not allow_fallback or model.slug == self.fallback_slug or content_parts:
                raise

            fallback_triggered = True
            model = self.registry.get_model(self.fallback_slug)
            fallback_cap = model.resolve_max_tokens(req.max_tokens)
            fallback_msgs = self._prepare_messages(req, model=model, thinking_level=thinking)

            async for kind, payload_val in _run_model_stream(model, fallback_msgs, fallback_cap, 0):
                if kind == "reasoning":
                    reasoning_parts.append(payload_val)
                    yield {
                        "event": "reasoning",
                        "data": {"delta": payload_val, "model": model.resolve_upstream_model(), "request_id": req_id, "part": 1},
                    }
                elif kind == "token":
                    if t1 is None:
                        t1 = time.perf_counter()
                    content_parts.append(payload_val)
                    yield {
                        "event": "token",
                        "data": {"delta": payload_val, "model": model.resolve_upstream_model(), "request_id": req_id, "part": 1},
                    }
                elif kind == "part_done":
                    _, part_finish, part_usage, part_upstream = payload_val
                    finish_reason = part_finish
                    upstream_model = part_upstream
                    prompt_tokens_total += int(part_usage.get("prompt_tokens") or 0)
                    completion_tokens_total += int(part_usage.get("completion_tokens") or 0)

        dt = max(0.001, time.perf_counter() - t0)
        tot_ms = round(dt * 1000.0, 2)
        ttft_ms = round((t1 - t0) * 1000.0, 2) if t1 is not None else tot_ms
        full_text = "".join(content_parts)
        full_reasoning = "".join(reasoning_parts)
        est_tokens = (
            completion_tokens_total
            if completion_tokens_total > 0
            else (max(1, len(full_text) // 4) if full_text else max(1, len(content_parts)))
        )
        reasoning_tokens = max(0, len(full_reasoning) // 4) if full_reasoning else 0

        metrics = InferenceMetrics(
            model_slug=model.slug,
            provider_type=model.provider_type,
            upstream_model=upstream_model,
            fallback_triggered=fallback_triggered,
            ttft_ms=ttft_ms,
            total_latency_ms=tot_ms,
            estimated_tokens=est_tokens,
            prompt_tokens=prompt_tokens_total,
            completion_tokens=completion_tokens_total or est_tokens,
            reasoning_tokens=reasoning_tokens,
            tokens_per_second=round(est_tokens / dt, 2),
            max_output_tokens_budget=token_cap,
            thinking_level=thinking,
            finish_reason=finish_reason,
            continuation_count=continuation_count,
        )
        m_dict = metrics.model_dump() if hasattr(metrics, "model_dump") else metrics.dict()
        yield {"event": "done", "data": m_dict}

    async def generate_with_reasoning(
        self,
        req: InferenceGenerateRequest,
        request_id: Optional[str] = None,
    ) -> Tuple[str, str, InferenceMetrics]:
        out: List[str] = []
        reasoning: List[str] = []
        met: Optional[InferenceMetrics] = None
        async for packet in self.stream_with_fallback(req, request_id=request_id):
            if packet["event"] == "token":
                out.append(packet["data"]["delta"])  # type: ignore[index]
            elif packet["event"] == "reasoning":
                reasoning.append(packet["data"]["delta"])  # type: ignore[index]
            elif packet["event"] == "done":
                met = InferenceMetrics(**packet["data"])  # type: ignore[arg-type]
        if met is None:
            raise RuntimeError("Inference stream completed without metrics packet.")
        return "".join(out), "".join(reasoning), met

    async def generate_complete(
        self,
        req: InferenceGenerateRequest,
        request_id: Optional[str] = None,
    ) -> Tuple[str, InferenceMetrics]:
        content, _, met = await self.generate_with_reasoning(req, request_id=request_id)
        return content, met


ai_orchestrator = AIOrchestrator()
