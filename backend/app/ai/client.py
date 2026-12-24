"""
LUMO First-Party Self-Hosted Inference Client (LUMO Pro Foundation Adapter).

Routes inference strictly to our local `lumo_inference_adapter` (`lumo-pro`) or an
explicitly validated self-hosted local runtime. All external third-party AI provider
hosts are permanently blocked.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, AsyncGenerator, Callable, Dict, Iterator, List, Optional

import httpx

from app.ai.lumo_adapter import (
    OFFICIAL_MODEL_ID,
    LumoInferenceUnavailableError,
    lumo_inference_adapter,
)
from app.ai.registry import (
    AIModelConfig,
    FORBIDDEN_EXTERNAL_HOSTS as REGISTRY_FORBIDDEN_HOSTS,
)

try:
    from app.core.contracts import (
        FORBIDDEN_EXTERNAL_HOSTS as CONTRACT_FORBIDDEN_HOSTS,
        InferenceBackendType,
        InferenceRequestContract,
        InferenceResponseContract,
        LumoErrorCode,
        ServiceErrorResult,
    )
except ImportError:
    from backend.app.core.contracts import (  # type: ignore
        FORBIDDEN_EXTERNAL_HOSTS as CONTRACT_FORBIDDEN_HOSTS,
        InferenceBackendType,
        InferenceRequestContract,
        InferenceResponseContract,
        LumoErrorCode,
        ServiceErrorResult,
    )

logger = logging.getLogger("lumo.ai.client")

ALL_FORBIDDEN_EXTERNAL_HOSTS = frozenset(REGISTRY_FORBIDDEN_HOSTS) | frozenset(
    CONTRACT_FORBIDDEN_HOSTS
)

_SECRET_TOKEN_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._~+/=-]{12,}|"
    r"\b(?:sk-(?:proj-|or-v1-)?[A-Za-z0-9_-]{16,}|gsk_[A-Za-z0-9]{16,}|"
    r"AIza[0-9A-Za-z_-]{25,}|nvapi-[A-Za-z0-9_-]{8,}|cfut_[A-Za-z0-9_-]{16,})\b)",
    re.I,
)
_STREAM_HTTP_TIMEOUT = httpx.Timeout(connect=15.0, read=55.0, write=30.0, pool=15.0)


def redact_secrets(text: str, extra_secrets: Optional[List[str]] = None) -> str:
    """Scrubs API keys and Bearer tokens from error strings and logs."""
    cleaned = _SECRET_TOKEN_RE.sub("***REDACTED***", str(text or ""))
    for secret in extra_secrets or []:
        s = (secret or "").strip()
        if len(s) >= 6:
            cleaned = cleaned.replace(s, "***REDACTED***")
    return cleaned


class InferenceConfigurationError(RuntimeError):
    def __init__(self, code: LumoErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class HardwareDetector:
    """Detects actual CPU and GPU/VRAM availability on the host machine."""

    @staticmethod
    def detect() -> Dict[str, Any]:
        cpu_count = os.cpu_count() or 1
        gpu_available = False
        gpu_devices: List[Dict[str, Any]] = []

        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            try:
                import subprocess

                out = subprocess.check_output(
                    [
                        nvidia_smi,
                        "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=2.0,
                    text=True,
                )
                for line in out.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 4:
                        gpu_available = True
                        gpu_devices.append(
                            {
                                "name": parts[0],
                                "vram_total_mb": float(parts[1]),
                                "vram_used_mb": float(parts[2]),
                                "gpu_utilization_pct": float(parts[3]),
                            }
                        )
            except Exception:
                pass

        return {
            "platform": platform.system(),
            "architecture": platform.machine(),
            "cpu_cores": cpu_count,
            "gpu_available": gpu_available,
            "gpu_count": len(gpu_devices),
            "gpus": gpu_devices,
            "recommended_backend": "local_lumo_foundation",
        }


class SelfHostedInferenceClient:
    """First-party LUMO Pro inference client (external third-party AI providers blocked)."""

    def __init__(
        self,
        backend_type: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        model_weights_path: Optional[str] = None,
        timeout_seconds: float = 60.0,
        max_queue_size: int = 64,
        max_retries: int = 1,
    ) -> None:
        self.backend_type_raw = (
            backend_type
            or os.getenv("LUMO_INFERENCE_BACKEND", "local_lumo_foundation").strip().lower()
        )
        self.endpoint_url = (
            endpoint_url or os.getenv("LUMO_INFERENCE_BASE_URL", "").strip()
        )
        self.model_weights_path = (
            model_weights_path or os.getenv("LUMO_PRO_CHECKPOINT_PATH", "").strip()
        )
        self.timeout_seconds = float(
            os.getenv("LUMO_PRO_REQUEST_TIMEOUT_SECONDS", str(timeout_seconds))
        )
        self.max_queue_size = max_queue_size
        self.max_retries = max(0, max_retries)

        self._lock = threading.Lock()
        self._active_requests: int = 0
        self._cancelled_requests: set[str] = set()
        self._test_transport: Optional[
            Callable[[InferenceRequestContract], InferenceResponseContract]
        ] = None

        self._total_requests: int = 0
        self._failed_requests: int = 0
        self._total_latency_ms: float = 0.0
        self._total_tps: float = 0.0
        self._completed_requests: int = 0

        if self.endpoint_url:
            self._validate_endpoint_url(self.endpoint_url)

    @staticmethod
    def _validate_endpoint_url(url: str) -> None:
        parsed = urllib.parse.urlparse(url.strip())
        if parsed.scheme.lower() not in ("http", "https"):
            raise PermissionError(
                f"SECURITY VIOLATION: Disallowed URL scheme '{parsed.scheme}'."
            )
        host = (parsed.hostname or "").lower()
        if not host:
            raise ValueError(f"Invalid inference endpoint URL: {url}")
        for forbidden in ALL_FORBIDDEN_EXTERNAL_HOSTS:
            if host == forbidden or host.endswith(f".{forbidden}"):
                raise PermissionError(
                    f"SECURITY VIOLATION: External hosted AI provider '{host}' is blocked in LUMO."
                )

    @staticmethod
    def _validate_self_hosted_url(url: str) -> None:
        SelfHostedInferenceClient._validate_endpoint_url(url)

    def _resolve_chat_completions_url(self, backend: InferenceBackendType) -> str:
        base = self.endpoint_url.rstrip("/")
        if backend == InferenceBackendType.OLLAMA_LOCAL and not base.endswith("/v1"):
            return f"{base}/v1/chat/completions"
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    def _local_foundation_ready(self) -> bool:
        st = lumo_inference_adapter.get_model_status()
        return bool(st.get("available"))

    def resolve_backend_type(self) -> InferenceBackendType:
        local_enum = getattr(
            InferenceBackendType,
            "LOCAL_LUMO_FOUNDATION",
            InferenceBackendType.LLAMA_CPP,
        )
        if self._test_transport is not None:
            return local_enum
        if self._local_foundation_ready():
            return local_enum
        if self.endpoint_url:
            if self.backend_type_raw == "vllm":
                return InferenceBackendType.VLLM
            if self.backend_type_raw == "ollama" or "11434" in self.endpoint_url:
                return InferenceBackendType.OLLAMA_LOCAL
            return InferenceBackendType.LLAMA_CPP
        return InferenceBackendType.UNCONFIGURED

    def is_configured(self) -> bool:
        if self._test_transport is not None:
            return True
        if self._local_foundation_ready():
            return True
        if self.endpoint_url:
            self._validate_endpoint_url(self.endpoint_url)
            return True
        return False

    def cancel_request(self, request_id: str) -> bool:
        with self._lock:
            if len(self._cancelled_requests) > 1000:
                self._cancelled_requests.clear()
            self._cancelled_requests.add(request_id)
        lumo_inference_adapter.cancel_request(request_id)
        return True

    def is_cancelled(self, request_id: str) -> bool:
        with self._lock:
            return request_id in self._cancelled_requests

    def _clear_cancelled(self, request_id: str) -> None:
        with self._lock:
            self._cancelled_requests.discard(request_id)

    def queue_depth(self) -> int:
        with self._lock:
            return self._active_requests

    def get_metrics(self) -> Dict[str, Any]:
        with self._lock:
            avg_lat = (
                round(self._total_latency_ms / self._completed_requests, 2)
                if self._completed_requests > 0
                else 0.0
            )
            avg_tps = (
                round(self._total_tps / self._completed_requests, 2)
                if self._completed_requests > 0
                else 0.0
            )
            return {
                "active_requests": self._active_requests,
                "total_requests": self._total_requests,
                "completed_requests": self._completed_requests,
                "failed_requests": self._failed_requests,
                "avg_latency_ms": avg_lat,
                "avg_tokens_per_second": avg_tps,
            }

    def _record_success(self, latency_ms: float, tps: float) -> None:
        with self._lock:
            self._completed_requests += 1
            self._total_latency_ms += latency_ms
            self._total_tps += tps

    def _record_failure(self) -> None:
        with self._lock:
            self._failed_requests += 1

    def check_health(self) -> Dict[str, Any]:
        hw = HardwareDetector.detect()
        backend = self.resolve_backend_type()
        metrics = self.get_metrics()
        local_status = lumo_inference_adapter.get_model_status()

        if self._test_transport is not None:
            return {
                "status": "HEALTHY",
                "healthy": True,
                "backend": backend.value,
                "queue_depth": self.queue_depth(),
                "metrics": metrics,
                "hardware": hw,
            }

        if local_status.get("available"):
            return {
                "status": "HEALTHY",
                "healthy": True,
                "backend": "local_lumo_foundation",
                "model_id": OFFICIAL_MODEL_ID,
                "checkpoint_step": local_status.get("checkpoint_step"),
                "device": local_status.get("device"),
                "queue_depth": self.queue_depth(),
                "metrics": metrics,
                "hardware": hw,
            }

        if self.endpoint_url:
            base = self.endpoint_url.rstrip("/")
            for path in ("/health", "/v1/models", "/api/tags"):
                try:
                    req = urllib.request.Request(f"{base}{path}", method="GET")
                    with urllib.request.urlopen(req, timeout=3.0) as resp:
                        if 200 <= resp.status < 300:
                            return {
                                "status": "HEALTHY",
                                "healthy": True,
                                "backend": backend.value,
                                "endpoint": self.endpoint_url,
                                "queue_depth": self.queue_depth(),
                                "metrics": metrics,
                                "hardware": hw,
                            }
                except Exception:
                    continue
            return {
                "status": LumoErrorCode.AI_SERVICE_UNAVAILABLE.value,
                "healthy": False,
                "backend": backend.value,
                "endpoint": self.endpoint_url,
                "queue_depth": self.queue_depth(),
                "metrics": metrics,
                "hardware": hw,
                "detail": f"Configured self-hosted server at {self.endpoint_url} is unreachable.",
            }

        return {
            "status": str(
                local_status.get("status_code") or LumoErrorCode.MODEL_NOT_CONFIGURED.value
            ),
            "healthy": False,
            "backend": "local_lumo_foundation",
            "model_id": OFFICIAL_MODEL_ID,
            "queue_depth": self.queue_depth(),
            "metrics": metrics,
            "hardware": hw,
            "detail": str(
                local_status.get("detail")
                or "Train LUMO Pro and set LUMO_PRO_CHECKPOINT_PATH to a verified local checkpoint."
            ),
        }

    def _build_request_headers(self, stream: bool) -> Dict[str, str]:
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        api_key = os.getenv("LUMO_INFERENCE_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _build_chat_payload(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int],
        temperature: float,
        top_p: float,
        stream: bool,
        stop_sequences: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model_id or OFFICIAL_MODEL_ID,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "stream": stream,
        }
        if max_tokens is not None and max_tokens > 0:
            payload["max_tokens"] = int(max_tokens)
        if stop_sequences:
            payload["stop"] = stop_sequences
        return payload

    def _call_local_lumo_sync(
        self,
        request: InferenceRequestContract,
        backend: InferenceBackendType,
    ) -> InferenceResponseContract:
        engine = lumo_inference_adapter.ensure_ready_or_raise()
        gen_cfg = lumo_inference_adapter._build_gen_config(
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stop_sequences=request.stop_sequences,
            timeout_sec=request.timeout_seconds or self.timeout_seconds,
        )
        res = engine.generate(
            prompt=None,
            messages=request.messages,
            generation_config=gen_cfg,
        )
        return InferenceResponseContract(
            request_id=request.request_id,
            model_id=OFFICIAL_MODEL_ID,
            backend=backend,
            content=res.text,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            total_tokens=res.total_tokens,
            ttft_ms=res.ttft_ms,
            latency_ms=res.total_latency_ms,
            tokens_per_second=res.tokens_per_sec,
            finish_reason=res.finish_reason,
        )

    def generate_contract(
        self, request: InferenceRequestContract
    ) -> InferenceResponseContract:
        backend = self.resolve_backend_type()

        if not self.is_configured():
            st = lumo_inference_adapter.get_model_status()
            return InferenceResponseContract(
                request_id=request.request_id,
                model_id=request.model_id or OFFICIAL_MODEL_ID,
                backend=InferenceBackendType.UNCONFIGURED,
                content=LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                finish_reason="error",
                error=ServiceErrorResult(
                    error_code=LumoErrorCode.MODEL_NOT_CONFIGURED,
                    message=str(st.get("detail") or LumoErrorCode.MODEL_NOT_CONFIGURED.value),
                    retryable=False,
                ),
            )

        if self.is_cancelled(request.request_id):
            self._clear_cancelled(request.request_id)
            return InferenceResponseContract(
                request_id=request.request_id,
                model_id=request.model_id or OFFICIAL_MODEL_ID,
                backend=backend,
                content="",
                finish_reason="cancelled",
            )

        with self._lock:
            if self._active_requests >= self.max_queue_size:
                return InferenceResponseContract(
                    request_id=request.request_id,
                    model_id=request.model_id or OFFICIAL_MODEL_ID,
                    backend=backend,
                    content=LumoErrorCode.AI_SERVICE_UNAVAILABLE.value,
                    finish_reason="error",
                    error=ServiceErrorResult(
                        error_code=LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                        message="Inference request queue is full.",
                        retryable=True,
                    ),
                )
            self._active_requests += 1
            self._total_requests += 1

        start_ts = time.perf_counter()
        try:
            if self._test_transport is not None:
                resp = self._test_transport(request)
                if resp.error is None:
                    self._record_success(resp.latency_ms or 1.0, resp.tokens_per_second or 1.0)
                else:
                    self._record_failure()
                return resp

            if self._local_foundation_ready():
                resp = self._call_local_lumo_sync(request, backend)
                self._record_success(resp.latency_ms, resp.tokens_per_second)
                return resp

            if self.endpoint_url:
                resp = self._call_http_inference_with_retry(request, backend, start_ts)
                self._record_success(resp.latency_ms, resp.tokens_per_second)
                return resp

            return InferenceResponseContract(
                request_id=request.request_id,
                model_id=request.model_id or OFFICIAL_MODEL_ID,
                backend=InferenceBackendType.UNCONFIGURED,
                content=LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                finish_reason="error",
                error=ServiceErrorResult(
                    error_code=LumoErrorCode.MODEL_NOT_CONFIGURED,
                    message=LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                ),
            )
        except PermissionError:
            self._record_failure()
            raise
        except Exception as exc:
            self._record_failure()
            latency_ms = (time.perf_counter() - start_ts) * 1000.0
            safe_reason = redact_secrets(str(exc))
            logger.error("Inference error (%s): %s", backend.value, safe_reason)
            return InferenceResponseContract(
                request_id=request.request_id,
                model_id=request.model_id or OFFICIAL_MODEL_ID,
                backend=backend,
                content=LumoErrorCode.AI_SERVICE_UNAVAILABLE.value,
                latency_ms=round(latency_ms, 2),
                finish_reason="error",
                error=ServiceErrorResult(
                    error_code=LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                    message=LumoErrorCode.AI_SERVICE_UNAVAILABLE.value,
                    retryable=True,
                    details={"reason": safe_reason},
                ),
            )
        finally:
            with self._lock:
                self._active_requests = max(0, self._active_requests - 1)
            self._clear_cancelled(request.request_id)

    def _call_http_inference_with_retry(
        self,
        request: InferenceRequestContract,
        backend: InferenceBackendType,
        start_ts: float,
    ) -> InferenceResponseContract:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            if self.is_cancelled(request.request_id):
                return InferenceResponseContract(
                    request_id=request.request_id,
                    model_id=request.model_id or OFFICIAL_MODEL_ID,
                    backend=backend,
                    content="",
                    finish_reason="cancelled",
                )
            try:
                return self._call_http_inference(request, backend, start_ts)
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in (429, 502, 503, 504) or attempt == self.max_retries:
                    raise
                time.sleep(0.5 * (attempt + 1))
            except Exception as exc:
                last_exc = exc
                if attempt == self.max_retries:
                    raise
                time.sleep(0.35 * (attempt + 1))
        raise last_exc or RuntimeError("Inference failed after retries")

    def _call_http_inference(
        self,
        request: InferenceRequestContract,
        backend: InferenceBackendType,
        start_ts: float,
    ) -> InferenceResponseContract:
        self._validate_endpoint_url(self.endpoint_url)
        url = self._resolve_chat_completions_url(backend)
        headers = self._build_request_headers(stream=False)
        payload = self._build_chat_payload(
            model_id=request.model_id,
            messages=request.messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stream=False,
            stop_sequences=request.stop_sequences,
        )

        data = json.dumps(payload).encode("utf-8")
        http_req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        timeout = request.timeout_seconds or self.timeout_seconds
        with urllib.request.urlopen(http_req, timeout=timeout) as resp:
            raw_body = resp.read().decode("utf-8")
            parsed = json.loads(raw_body)

        latency_ms = (time.perf_counter() - start_ts) * 1000.0
        choices = parsed.get("choices") or []
        if not choices:
            raise RuntimeError("Empty choices returned from self-hosted inference server")

        message_obj = choices[0].get("message") or {}
        content = message_obj.get("content") or choices[0].get("text") or ""
        finish_reason = choices[0].get("finish_reason") or "stop"

        usage = parsed.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(
            usage.get("completion_tokens") or max(1, len(content) // 4)
        )
        total_tokens = int(
            usage.get("total_tokens") or (prompt_tokens + completion_tokens)
        )
        tps = (completion_tokens / (latency_ms / 1000.0)) if latency_ms > 0 else 0.0

        return InferenceResponseContract(
            request_id=request.request_id,
            model_id=request.model_id or OFFICIAL_MODEL_ID,
            backend=backend,
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            ttft_ms=round(min(latency_ms * 0.25, 250.0), 2),
            latency_ms=round(latency_ms, 2),
            tokens_per_second=round(tps, 2),
            finish_reason=finish_reason,
        )

    def stream_tokens(self, request: InferenceRequestContract) -> Iterator[str]:
        resp = self.generate_contract(request)
        if resp.error is not None:
            yield resp.error.error_code.value
            return

        words = resp.content.split(" ")
        for idx, word in enumerate(words):
            if self.is_cancelled(request.request_id):
                break
            yield word if idx == len(words) - 1 else f"{word} "


class AIInferenceClient(SelfHostedInferenceClient):
    """Async first-party adapter bridging legacy callers to `lumo_inference_adapter`."""

    def __init__(
        self,
        backend_type: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        model_weights_path: Optional[str] = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        super().__init__(
            backend_type=backend_type,
            endpoint_url=endpoint_url,
            model_weights_path=model_weights_path,
            timeout_seconds=timeout_seconds,
        )
        self._loaded_models: set[str] = set()
        self._async_http: Optional[httpx.AsyncClient] = None

    def _get_async_http(self) -> httpx.AsyncClient:
        if self._async_http is None or self._async_http.is_closed:
            self._async_http = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=15.0,
                    read=self.timeout_seconds,
                    write=30.0,
                    pool=15.0,
                ),
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=12),
            )
        return self._async_http

    def load_model(self, model_slug: str = OFFICIAL_MODEL_ID) -> Dict[str, Any]:
        try:
            st = lumo_inference_adapter.load_model()
            self._loaded_models.add(OFFICIAL_MODEL_ID)
            return {
                "model_slug": OFFICIAL_MODEL_ID,
                "loaded": bool(st.get("loaded")),
                "status": "READY" if st.get("available") else str(st.get("status_code")),
            }
        except LumoInferenceUnavailableError as exc:
            return {
                "model_slug": model_slug or OFFICIAL_MODEL_ID,
                "loaded": False,
                "status": "BLOCKED",
                "reason": exc.status_code,
                "detail": exc.message,
            }

    def unload_model(self, model_slug: str = OFFICIAL_MODEL_ID) -> Dict[str, Any]:
        self._loaded_models.discard(model_slug)
        self._loaded_models.discard(OFFICIAL_MODEL_ID)
        lumo_inference_adapter.unload_model()
        return {"model_slug": OFFICIAL_MODEL_ID, "loaded": False, "status": "UNLOADED"}

    async def shutdown(self) -> None:
        self._loaded_models.clear()
        await asyncio.to_thread(lumo_inference_adapter.unload_model)
        if self._async_http is not None and not self._async_http.is_closed:
            await self._async_http.aclose()
            self._async_http = None

    async def stream_chat_events(
        self,
        model_config: AIModelConfig,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
        stop_sequences: Optional[List[str]] = None,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        _ = enable_thinking
        req_id = request_id or f"req-{uuid.uuid4().hex[:12]}"
        resolved_max_tokens = model_config.resolve_max_tokens(max_tokens)
        resolved_temp = (
            float(temperature)
            if temperature is not None
            else float(getattr(model_config, "default_temperature", 0.7))
        )
        resolved_top_p = (
            float(top_p)
            if top_p is not None
            else float(getattr(model_config, "default_top_p", 0.9))
        )
        upstream_model = model_config.resolve_upstream_model()

        if self._test_transport is not None:
            req_contract = InferenceRequestContract(
                request_id=req_id,
                model_id=upstream_model,
                messages=messages,
                max_tokens=resolved_max_tokens,
                temperature=resolved_temp,
                top_p=resolved_top_p,
                stream=True,
                stop_sequences=stop_sequences or [],
                timeout_seconds=self.timeout_seconds,
            )
            resp = await asyncio.to_thread(self.generate_contract, req_contract)
            if resp.error is not None:
                raise InferenceConfigurationError(
                    resp.error.error_code,
                    f"[{resp.error.error_code.value}] Inference for '{model_config.slug}' failed: {resp.error.message}",
                )
            words = resp.content.split(" ") if resp.content else []
            for idx, word in enumerate(words):
                if self.is_cancelled(req_id):
                    yield {
                        "type": "finish",
                        "finish_reason": "cancelled",
                        "usage": {},
                        "upstream_model": upstream_model,
                    }
                    return
                yield {"type": "content", "delta": word if idx == len(words) - 1 else f"{word} "}
            yield {
                "type": "finish",
                "finish_reason": resp.finish_reason or "stop",
                "usage": {
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "total_tokens": resp.total_tokens,
                },
                "upstream_model": upstream_model,
            }
            return

        # Primary path: first-party local LUMO Pro foundation engine
        if not self.endpoint_url:
            try:
                async for packet in lumo_inference_adapter.generate_stream(
                    messages=messages,
                    request_id=req_id,
                    max_tokens=resolved_max_tokens,
                    temperature=resolved_temp,
                    top_p=resolved_top_p,
                    stop_sequences=stop_sequences,
                    timeout_sec=self.timeout_seconds,
                ):
                    ev = packet.get("event")
                    data = packet.get("data") or {}
                    if ev == "token" and data.get("delta"):
                        yield {"type": "content", "delta": str(data["delta"])}
                    elif ev == "done":
                        yield {
                            "type": "finish",
                            "finish_reason": str(data.get("finish_reason") or "stop"),
                            "usage": {
                                "prompt_tokens": int(data.get("prompt_tokens") or 0),
                                "completion_tokens": int(data.get("completion_tokens") or 0),
                                "total_tokens": int(data.get("prompt_tokens") or 0)
                                + int(data.get("completion_tokens") or 0),
                            },
                            "upstream_model": str(data.get("upstream_model") or upstream_model),
                        }
                return
            except LumoInferenceUnavailableError as exc:
                err_code = (
                    LumoErrorCode.MODEL_NOT_CONFIGURED
                    if exc.status_code
                    in ("MODEL_NOT_CONFIGURED", "MODEL_NOT_TRAINED", "MODEL_CHECKPOINT_NOT_FOUND")
                    else LumoErrorCode.AI_SERVICE_UNAVAILABLE
                )
                raise InferenceConfigurationError(
                    err_code, f"[{exc.status_code}] {exc.message}"
                ) from exc

        # Optional explicitly configured self-hosted internal endpoint (never external AI APIs)
        self._validate_endpoint_url(self.endpoint_url)
        backend = self.resolve_backend_type()
        url = self._resolve_chat_completions_url(backend)
        headers = self._build_request_headers(stream=True)
        payload = self._build_chat_payload(
            model_id=upstream_model,
            messages=messages,
            max_tokens=resolved_max_tokens,
            temperature=resolved_temp,
            top_p=resolved_top_p,
            stream=True,
            stop_sequences=stop_sequences,
        )

        with self._lock:
            self._active_requests += 1
            self._total_requests += 1

        start_ts = time.perf_counter()
        emitted_chunks = 0
        finish_reason = "stop"
        usage_data: Dict[str, Any] = {}

        try:
            client = self._get_async_http()
            async with client.stream(
                "POST",
                url,
                json=payload,
                headers=headers,
                timeout=_STREAM_HTTP_TIMEOUT,
            ) as response:
                if response.status_code == 429:
                    raise InferenceConfigurationError(
                        LumoErrorCode.RATE_LIMIT_EXCEEDED,
                        f"[{LumoErrorCode.RATE_LIMIT_EXCEEDED.value}] Self-hosted inference server rate-limited (HTTP 429).",
                    )
                if response.status_code >= 400:
                    raise InferenceConfigurationError(
                        LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                        f"[{LumoErrorCode.AI_SERVICE_UNAVAILABLE.value}] Self-hosted inference server returned HTTP {response.status_code}.",
                    )

                line_iter = response.aiter_lines().__aiter__()
                while True:
                    chunk_timeout = 50.0 if emitted_chunks == 0 else 20.0
                    try:
                        line = await asyncio.wait_for(
                            line_iter.__anext__(), timeout=chunk_timeout
                        )
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError:
                        if emitted_chunks > 0:
                            finish_reason = "stalled"
                            break
                        raise
                    if self.is_cancelled(req_id):
                        finish_reason = "cancelled"
                        break
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        break
                    try:
                        parsed = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed.get("usage"), dict):
                        usage_data = parsed["usage"]
                    choices = parsed.get("choices") or []
                    if not choices:
                        continue
                    choice0 = choices[0]
                    if choice0.get("finish_reason"):
                        finish_reason = str(choice0["finish_reason"])
                    delta_obj = choice0.get("delta") or {}
                    content_delta = delta_obj.get("content")
                    if content_delta:
                        emitted_chunks += 1
                        yield {"type": "content", "delta": str(content_delta)}

            latency_ms = (time.perf_counter() - start_ts) * 1000.0
            tps = (emitted_chunks / (latency_ms / 1000.0)) if latency_ms > 0 else 0.0
            self._record_success(latency_ms, tps)
            yield {
                "type": "finish",
                "finish_reason": finish_reason,
                "usage": usage_data,
                "upstream_model": upstream_model,
            }
        except InferenceConfigurationError:
            self._record_failure()
            raise
        except asyncio.CancelledError:
            self.cancel_request(req_id)
            raise
        except Exception as exc:
            self._record_failure()
            safe_msg = redact_secrets(str(exc))
            raise InferenceConfigurationError(
                LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                f"[{LumoErrorCode.AI_SERVICE_UNAVAILABLE.value}] Streaming failed for '{model_config.slug}': {safe_msg}",
            ) from exc
        finally:
            with self._lock:
                self._active_requests = max(0, self._active_requests - 1)
            self._clear_cancelled(req_id)

    async def stream_chat_completion(
        self,
        model_config: AIModelConfig,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop_sequences: Optional[List[str]] = None,
        request_id: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
    ) -> AsyncGenerator[str, None]:
        """Backward-compatible content-only stream."""
        async for evt in self.stream_chat_events(
            model_config=model_config,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            stop_sequences=stop_sequences,
            request_id=request_id,
        ):
            if evt.get("type") == "content" and evt.get("delta"):
                yield str(evt["delta"])


ai_client = AIInferenceClient()

LumoAIClient = AIInferenceClient
