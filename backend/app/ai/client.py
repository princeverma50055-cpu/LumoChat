from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
import os
import time
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from app.ai.registry import (
    DEFAULT_MODEL_SLUG,
    get_model_profile,
    normalize_model_slug,
    resolve_reasoning_effort,
    resolve_upstream_model,
)

logger = logging.getLogger("lumo.ai.client")

GOOGLE_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"

RETRYABLE_HTTP_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504}


@dataclass
class ProviderEndpoint:
    name: str
    label: str
    base_url: str
    api_key: str
    backend_type: str
    priority: int
    timeout_s: float = 120.0
    extra_headers: Optional[Dict[str, str]] = None

    def chat_completions_url(self) -> str:
        clean = self.base_url.strip().rstrip("/")
        if clean.endswith("/chat/completions"):
            return clean
        if self.backend_type == "ollama" and not clean.endswith("/v1"):
            return f"{clean}/v1/chat/completions"
        return f"{clean}/chat/completions"

    def models_url(self) -> str:
        clean = self.base_url.strip().rstrip("/")
        if clean.endswith("/chat/completions"):
            return clean[: -len("/chat/completions")] + "/models"
        if self.backend_type == "ollama" and not clean.endswith("/v1"):
            return f"{clean}/v1/models"
        return f"{clean}/models"

    def build_headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.extra_headers:
            headers.update(self.extra_headers)
        return headers


@dataclass
class ProviderCircuitState:
    provider: str
    consecutive_failures: int = 0
    cooldown_until: float = 0.0
    total_requests: int = 0
    total_successes: int = 0
    total_failures: int = 0
    last_error: Optional[str] = None
    last_latency_ms: Optional[float] = None
    last_upstream_model: Optional[str] = None

    def is_open(self) -> bool:
        return time.time() < self.cooldown_until

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["state"] = "OPEN" if self.is_open() else "CLOSED"
        d["cooldown_remaining_s"] = max(0.0, round(self.cooldown_until - time.time(), 1))
        return d


class LumoAIClient:
    """
    Production Multi-Provider LLM Engine for LUMO AI.

    Failover Priority Chain (automatically constructed from environment):
      1. Custom / Self-Hosted Inference (`LUMO_INFERENCE_BASE_URL` — vLLM, Ollama, llama.cpp, RunPod)
      2. Google AI Studio (`GEMINI_API_KEY` or `GOOGLE_API_KEY` — Gemini 3.8 Flash / 4 Hydrogen / 4 Neon)
      3. GroqCloud (`GROQ_API_KEY` — GPT-OSS 120B / Qwen3.8 27B / Llama 3.3 70B)
      4. OpenRouter (`OPENROUTER_API_KEY` — Free & open-weights fallback pool)

    Features:
      - Automatic 429 / 5xx / timeout circuit breaker with instant provider failover
      - Seamless upstream model slug translation (`lumo-pro` -> provider model ID)
      - OpenAI-compatible SSE token streaming & non-streaming completion
      - Zero fake/mock replies: fails honestly with `MODEL_NOT_CONFIGURED` if no provider is configured
    """

    def __init__(self) -> None:
        self._circuits: Dict[str, ProviderCircuitState] = {}
        self._http_client: Optional[httpx.AsyncClient] = None
        self.circuit_failure_threshold: int = int(os.getenv("LUMO_CIRCUIT_THRESHOLD", "2"))
        self.circuit_cooldown_s: float = float(os.getenv("LUMO_CIRCUIT_COOLDOWN_S", "45"))

    # ------------------------------------------------------------------
    # PROVIDER DISCOVERY & CONFIGURATION
    # ------------------------------------------------------------------

    def _infer_provider_name(self, base_url: str, backend_hint: str) -> str:
        low = base_url.lower()
        if "generativelanguage.googleapis.com" in low:
            return "google"
        if "api.groq.com" in low:
            return "groq"
        if "openrouter.ai" in low:
            return "openrouter"
        hint = (backend_hint or "").strip().lower()
        if hint in ("vllm", "ollama", "llamacpp", "google", "groq", "openrouter"):
            return hint
        return "custom"

    def get_provider_chain(self) -> List[ProviderEndpoint]:
        """Builds the ordered list of configured inference providers dynamically from env."""
        chain: List[ProviderEndpoint] = []
        seen_urls: set[str] = set()

        # 1. Explicit primary endpoint (Self-hosted GPU / vLLM / Ollama / Custom OpenAI URL)
        primary_url = os.getenv("LUMO_INFERENCE_BASE_URL", "").strip().rstrip("/")
        primary_key = os.getenv("LUMO_INFERENCE_API_KEY", "").strip()
        primary_backend = os.getenv("LUMO_INFERENCE_BACKEND", "openai").strip().lower()
        if primary_url:
            pname = self._infer_provider_name(primary_url, primary_backend)
            extra: Dict[str, str] = {}
            if pname == "openrouter":
                extra = {
                    "HTTP-Referer": os.getenv("LUMO_SITE_URL", "https://projectxhub.in"),
                    "X-Title": "LUMO AI",
                }
            chain.append(
                ProviderEndpoint(
                    name=pname,
                    label=f"Primary ({pname.upper()})",
                    base_url=primary_url,
                    api_key=primary_key or "sk-local",
                    backend_type=primary_backend or "openai",
                    priority=1,
                    extra_headers=extra or None,
                )
            )
            seen_urls.add(primary_url.lower())

        # 2. Google AI Studio (Free / High-quota Frontier Gemini OpenAI-Compatible API)
        gemini_key = (
            os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
            or os.getenv("LUMO_GEMINI_API_KEY", "").strip()
        )
        google_url = os.getenv("LUMO_GOOGLE_BASE_URL", GOOGLE_OPENAI_BASE_URL).strip().rstrip("/")
        if gemini_key and google_url.lower() not in seen_urls:
            chain.append(
                ProviderEndpoint(
                    name="google",
                    label="Google AI Studio",
                    base_url=google_url,
                    api_key=gemini_key,
                    backend_type="openai",
                    priority=2,
                )
            )
            seen_urls.add(google_url.lower())

        # 3. GroqCloud (Ultra-fast Reasoning & Coding Failover)
        groq_key = (
            os.getenv("GROQ_API_KEY", "").strip()
            or os.getenv("LUMO_GROQ_API_KEY", "").strip()
        )
        groq_url = os.getenv("LUMO_GROQ_BASE_URL", GROQ_OPENAI_BASE_URL).strip().rstrip("/")
        if groq_key and groq_url.lower() not in seen_urls:
            chain.append(
                ProviderEndpoint(
                    name="groq",
                    label="GroqCloud",
                    base_url=groq_url,
                    api_key=groq_key,
                    backend_type="openai",
                    priority=3,
                )
            )
            seen_urls.add(groq_url.lower())

        # 4. OpenRouter (Open-Weights Free Pool Failover)
        or_key = (
            os.getenv("OPENROUTER_API_KEY", "").strip()
            or os.getenv("LUMO_OPENROUTER_API_KEY", "").strip()
        )
        or_url = os.getenv("LUMO_OPENROUTER_BASE_URL", OPENROUTER_OPENAI_BASE_URL).strip().rstrip("/")
        if or_key and or_url.lower() not in seen_urls:
            chain.append(
                ProviderEndpoint(
                    name="openrouter",
                    label="OpenRouter",
                    base_url=or_url,
                    api_key=or_key,
                    backend_type="openai",
                    priority=4,
                    extra_headers={
                        "HTTP-Referer": os.getenv("LUMO_SITE_URL", "https://projectxhub.in"),
                        "X-Title": "LUMO AI",
                    },
                )
            )
            seen_urls.add(or_url.lower())

        return chain

    def is_configured(self) -> bool:
        """Returns True if at least one real inference provider is configured."""
        return len(self.get_provider_chain()) > 0

    def resolve_backend_type(self) -> str:
        chain = self.get_provider_chain()
        if not chain:
            return os.getenv("LUMO_INFERENCE_BACKEND", "unconfigured").strip().lower()
        return chain[0].backend_type

    def _resolve_chat_completions_url(
        self,
        backend: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> str:
        if base_url:
            clean = base_url.strip().rstrip("/")
            if clean.endswith("/chat/completions"):
                return clean
            if backend == "ollama" and not clean.endswith("/v1"):
                return f"{clean}/v1/chat/completions"
            return f"{clean}/chat/completions"

        chain = self.get_provider_chain()
        if chain:
            return chain[0].chat_completions_url()
        return ""

    def _get_async_http(self, timeout_s: float = 120.0) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            headers: Dict[str, str] = {}
            chain = self.get_provider_chain()
            if chain:
                headers = chain[0].build_headers()
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(timeout_s, connect=15.0),
                headers=headers,
                follow_redirects=True,
            )
        return self._http_client

    # ------------------------------------------------------------------
    # CIRCUIT BREAKER TELEMETRY
    # ------------------------------------------------------------------

    def _get_circuit(self, provider_name: str) -> ProviderCircuitState:
        if provider_name not in self._circuits:
            self._circuits[provider_name] = ProviderCircuitState(provider=provider_name)
        return self._circuits[provider_name]

    def _record_success(
        self,
        provider: ProviderEndpoint,
        upstream_model: str,
        latency_ms: float,
    ) -> None:
        c = self._get_circuit(provider.name)
        c.total_requests += 1
        c.total_successes += 1
        c.consecutive_failures = 0
        c.cooldown_until = 0.0
        c.last_error = None
        c.last_latency_ms = round(latency_ms, 2)
        c.last_upstream_model = upstream_model

    def _record_failure(
        self,
        provider: ProviderEndpoint,
        reason: str,
        status_code: Optional[int] = None,
    ) -> None:
        c = self._get_circuit(provider.name)
        c.total_requests += 1
        c.total_failures += 1
        c.consecutive_failures += 1
        c.last_error = reason[:260]
        # Immediately cool down on 429 rate-limit, or after threshold failures
        if status_code == 429 or c.consecutive_failures >= self.circuit_failure_threshold:
            cooldown = self.circuit_cooldown_s * (1.5 if status_code == 429 else 1.0)
            c.cooldown_until = time.time() + cooldown
            logger.warning(
                "Circuit OPEN for provider=%s (cooldown=%.0fs, reason=%s)",
                provider.name,
                cooldown,
                c.last_error,
            )

    def reset_circuits(self) -> None:
        for c in self._circuits.values():
            c.consecutive_failures = 0
            c.cooldown_until = 0.0
            c.last_error = None

    def _ordered_candidates(self) -> List[ProviderEndpoint]:
        chain = self.get_provider_chain()
        closed = [p for p in chain if not self._get_circuit(p.name).is_open()]
        opened = [p for p in chain if self._get_circuit(p.name).is_open()]
        # Always try healthy providers first; if all circuits are open, try oldest-cooled fallback
        return closed + opened

    # ------------------------------------------------------------------
    # PAYLOAD BUILDER
    # ------------------------------------------------------------------

    def resolve_upstream_model(self, model_slug: str, provider: ProviderEndpoint) -> str:
        return resolve_upstream_model(model_slug, provider.name)

    def _build_payload(
        self,
        provider: ProviderEndpoint,
        messages: List[Dict[str, Any]],
        model_slug: str,
        thinking_mode: Optional[str],
        temperature: float,
        max_tokens: Optional[int],
        stream: bool,
        tools: Optional[List[Dict[str, Any]]] = None,
        json_mode: bool = False,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        profile = get_model_profile(model_slug)
        upstream_model = self.resolve_upstream_model(model_slug, provider)
        safe_max_tokens = min(
            int(max_tokens or profile.max_output_tokens),
            profile.max_output_tokens,
        )

        payload: Dict[str, Any] = {
            "model": upstream_model,
            "messages": messages,
            "temperature": max(0.0, min(float(temperature), 2.0)),
            "max_tokens": safe_max_tokens,
            "stream": stream,
        }

        effort = resolve_reasoning_effort(thinking_mode, provider.name)
        if effort and provider.name == "google":
            payload["reasoning_effort"] = effort

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        if extra_body:
            for k, v in extra_body.items():
                if k not in ("model", "messages", "stream"):
                    payload[k] = v

        return payload

    # ------------------------------------------------------------------
    # STREAMING CHAT WITH AUTOMATIC MULTI-PROVIDER FAILOVER
    # ------------------------------------------------------------------

    async def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        model_slug: str = DEFAULT_MODEL_SLUG,
        thinking_mode: Optional[str] = "balanced",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Streams normalized events across the configured provider failover chain:
          - {"type": "provider_selected", "provider": ..., "upstream_model": ..., "failover_attempt": ...}
          - {"type": "token", "delta": "..."}
          - {"type": "done", "provider": ..., "upstream_model": ..., "latency_ms": ..., "text": "..."}
          - {"type": "error", "code": "...", "error": "..."}
        """
        if not self.is_configured():
            yield {
                "type": "error",
                "code": "MODEL_NOT_CONFIGURED",
                "error": (
                    "No LLM provider configured. Set GEMINI_API_KEY, GROQ_API_KEY, "
                    "OPENROUTER_API_KEY, or LUMO_INFERENCE_BASE_URL."
                ),
            }
            return

        candidates = self._ordered_candidates()
        canonical_slug = normalize_model_slug(model_slug)
        errors: List[str] = []

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=15.0),
            follow_redirects=True,
        ) as http:
            for attempt_idx, provider in enumerate(candidates):
                t0 = time.perf_counter()
                payload = self._build_payload(
                    provider=provider,
                    messages=messages,
                    model_slug=canonical_slug,
                    thinking_mode=thinking_mode,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                    tools=tools,
                    extra_body=extra_body,
                )
                upstream_model = str(payload["model"])
                url = provider.chat_completions_url()
                headers = provider.build_headers()

                collected: List[str] = []
                emitted_any_token = False

                try:
                    async with http.stream("POST", url, headers=headers, json=payload) as resp:
                        if resp.status_code >= 400:
                            body_preview = (await resp.aread()).decode("utf-8", errors="replace")[:260]
                            reason = f"{provider.name} HTTP {resp.status_code}: {body_preview}"
                            errors.append(reason)
                            self._record_failure(provider, reason, status_code=resp.status_code)
                            if resp.status_code in RETRYABLE_HTTP_STATUSES or attempt_idx < len(candidates) - 1:
                                continue
                            break

                        yield {
                            "type": "provider_selected",
                            "provider": provider.name,
                            "provider_label": provider.label,
                            "upstream_model": upstream_model,
                            "canonical_model": canonical_slug,
                            "failover_attempt": attempt_idx,
                        }

                        async for line in resp.aiter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if not raw or raw == "[DONE]":
                                if raw == "[DONE]":
                                    break
                                continue
                            try:
                                chunk = json.loads(raw)
                            except json.JSONDecodeError:
                                continue

                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            delta_obj = choices[0].get("delta") or {}
                            text_piece = delta_obj.get("content") or ""
                            if text_piece:
                                emitted_any_token = True
                                collected.append(text_piece)
                                yield {"type": "token", "delta": text_piece}

                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self._record_success(provider, upstream_model, elapsed_ms)
                    yield {
                        "type": "done",
                        "provider": provider.name,
                        "upstream_model": upstream_model,
                        "canonical_model": canonical_slug,
                        "latency_ms": round(elapsed_ms, 2),
                        "text": "".join(collected),
                    }
                    return

                except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPError) as exc:
                    reason = f"{provider.name} network error: {exc}"
                    errors.append(reason)
                    self._record_failure(provider, reason)
                    # Only fail over if we haven't already started streaming partial output
                    if not emitted_any_token and attempt_idx < len(candidates) - 1:
                        continue
                    break

        yield {
            "type": "error",
            "code": "AI_SERVICE_UNAVAILABLE",
            "error": "All configured LLM providers failed: " + " | ".join(errors[-3:]),
        }

    async def stream_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        model_slug: str = DEFAULT_MODEL_SLUG,
        thinking_mode: Optional[str] = "balanced",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> AsyncGenerator[str, None]:
        """Convenience generator yielding raw text deltas."""
        async for evt in self.stream_chat(
            messages=messages,
            model_slug=model_slug,
            thinking_mode=thinking_mode,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            if evt.get("type") == "token":
                yield str(evt.get("delta", ""))
            elif evt.get("type") == "error":
                raise RuntimeError(f"{evt.get('code')}: {evt.get('error')}")

    # ------------------------------------------------------------------
    # NON-STREAMING COMPLETION WITH AUTOMATIC FAILOVER
    # ------------------------------------------------------------------

    async def complete(
        self,
        messages: List[Dict[str, Any]],
        model_slug: str = DEFAULT_MODEL_SLUG,
        thinking_mode: Optional[str] = "balanced",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not self.is_configured():
            return {
                "ok": False,
                "code": "MODEL_NOT_CONFIGURED",
                "error": "No LLM provider configured.",
                "content": "",
            }

        candidates = self._ordered_candidates()
        canonical_slug = normalize_model_slug(model_slug)
        errors: List[str] = []

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=15.0),
            follow_redirects=True,
        ) as http:
            for attempt_idx, provider in enumerate(candidates):
                t0 = time.perf_counter()
                payload = self._build_payload(
                    provider=provider,
                    messages=messages,
                    model_slug=canonical_slug,
                    thinking_mode=thinking_mode,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=False,
                    json_mode=json_mode,
                    extra_body=extra_body,
                )
                upstream_model = str(payload["model"])
                try:
                    resp = await http.post(
                        provider.chat_completions_url(),
                        headers=provider.build_headers(),
                        json=payload,
                    )
                    if resp.status_code >= 400:
                        reason = f"{provider.name} HTTP {resp.status_code}: {resp.text[:240]}"
                        errors.append(reason)
                        self._record_failure(provider, reason, status_code=resp.status_code)
                        if attempt_idx < len(candidates) - 1:
                            continue
                        break

                    data = resp.json()
                    content = (
                        ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
                        or ""
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self._record_success(provider, upstream_model, elapsed_ms)
                    return {
                        "ok": True,
                        "content": content,
                        "provider": provider.name,
                        "provider_label": provider.label,
                        "upstream_model": upstream_model,
                        "canonical_model": canonical_slug,
                        "latency_ms": round(elapsed_ms, 2),
                        "usage": data.get("usage") or {},
                        "failover_attempt": attempt_idx,
                    }
                except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPError) as exc:
                    reason = f"{provider.name} network error: {exc}"
                    errors.append(reason)
                    self._record_failure(provider, reason)
                    if attempt_idx < len(candidates) - 1:
                        continue

        return {
            "ok": False,
            "code": "AI_SERVICE_UNAVAILABLE",
            "error": "All configured LLM providers failed: " + " | ".join(errors[-3:]),
            "content": "",
        }

    chat_completion = complete

    # ------------------------------------------------------------------
    # STATUS & LIVE HEALTH CHECK
    # ------------------------------------------------------------------

    def get_provider_status(self) -> Dict[str, Any]:
        chain = self.get_provider_chain()
        return {
            "configured": len(chain) > 0,
            "runtime_status_label": "READY" if chain else "MODEL NOT CONFIGURED",
            "provider_count": len(chain),
            "providers": [
                {
                    "name": p.name,
                    "label": p.label,
                    "priority": p.priority,
                    "backend_type": p.backend_type,
                    "base_url": p.base_url,
                    "mapped_models": {
                        "lumo-lite": resolve_upstream_model("lumo-lite", p.name),
                        "lumo-pro": resolve_upstream_model("lumo-pro", p.name),
                        "lumo-pro-ultra": resolve_upstream_model("lumo-pro-ultra", p.name),
                        "lumo-max": resolve_upstream_model("lumo-max", p.name),
                    },
                    "circuit": self._get_circuit(p.name).to_dict(),
                }
                for p in chain
            ],
        }

    async def health_check(self) -> Dict[str, Any]:
        status = self.get_provider_status()
        if not status["configured"]:
            return {**status, "reachable": False}

        chain = self.get_provider_chain()
        reachable_any = False
        probe_results: List[Dict[str, Any]] = []
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as http:
            for p in chain:
                t0 = time.perf_counter()
                try:
                    r = await http.get(p.models_url(), headers=p.build_headers())
                    ok = r.status_code < 400
                    if ok:
                        reachable_any = True
                    probe_results.append(
                        {
                            "provider": p.name,
                            "reachable": ok,
                            "http_status": r.status_code,
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        }
                    )
                except Exception as exc:
                    probe_results.append(
                        {
                            "provider": p.name,
                            "reachable": False,
                            "error": str(exc)[:180],
                        }
                    )
        return {**status, "reachable": reachable_any, "probes": probe_results}


ai_client = LumoAIClient()


def get_ai_client() -> LumoAIClient:
    return ai_client
