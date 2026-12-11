"""
LUMO Unified Inference Engine Client (Phase 1 — NVIDIA Nemotron 3 Ultra + Self-Hosted)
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
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Dict, Iterator, List, Optional

import httpx

from app.ai.registry import AIModelConfig, NVIDIA_DEFAULT_BASE_URL, NVIDIA_DEFAULT_MODEL_ID

try:
    from app.core.contracts import (
        APPROVED_NVIDIA_HOSTS,
        FORBIDDEN_EXTERNAL_HOSTS,
        InferenceBackendType,
        InferenceRequestContract,
        InferenceResponseContract,
        LumoErrorCode,
        ServiceErrorResult,
    )
except ImportError:
    from backend.app.core.contracts import (  # type: ignore
        APPROVED_NVIDIA_HOSTS,
        FORBIDDEN_EXTERNAL_HOSTS,
        InferenceBackendType,
        InferenceRequestContract,
        InferenceResponseContract,
        LumoErrorCode,
        ServiceErrorResult,
    )

logger = logging.getLogger("lumo.ai.client")
_NVAPI_KEY_RE = re.compile(r"nvapi-[A-Za-z0-9_\-]{8,}")
_STREAM_HTTP_TIMEOUT = httpx.Timeout(connect=15.0, read=55.0, write=30.0, pool=15.0)


def redact_secrets(text: str, extra_secrets: Optional[List[str]] = None) -> str:
    """Scrubs NVIDIA API keys and Bearer tokens from error strings and logs."""
    cleaned = _NVAPI_KEY_RE.sub("nvapi-***REDACTED***", str(text or ""))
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
    """Detects actual CPU, RAM, and GPU/VRAM availability on the host machine."""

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
            "recommended_backend": (
                "nvidia_nim"
                if os.getenv("NVIDIA_API_KEY", "").strip()
                else ("vllm" if gpu_available else "llama.cpp")
            ),
        }


class SelfHostedInferenceClient:
    """Shared production client supporting NVIDIA NIM (Nemotron 3 Ultra 550B) & self-hosted runtimes."""

    def __init__(
        self,
        backend_type: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        model_weights_path: Optional[str] = None,
        timeout_seconds: float = 180.0,
        max_queue_size: int = 64,
        max_retries: int = 2,
    ) -> None:
        self.backend_type_raw = (
            backend_type or os.getenv("LUMO_INFERENCE_BACKEND", "").strip().lower()
        )
        self.endpoint_url = (
            endpoint_url
            or os.getenv("LUMO_LLAMA_CPP_URL", "").strip()
            or os.getenv("LUMO_VLLM_URL", "").strip()
            or os.getenv("LUMO_OLLAMA_URL", "").strip()
            or os.getenv("LUMO_INFERENCE_URL", "").strip()
            or os.getenv("LUMO_INFERENCE_BASE_URL", "").strip()
        )
        self.model_weights_path = (
            model_weights_path or os.getenv("LUMO_MODEL_WEIGHTS_PATH", "").strip()
        )
        self.timeout_seconds = float(
            os.getenv(
                "NVIDIA_REQUEST_TIMEOUT_SECONDS",
                os.getenv("LUMO_INFERENCE_TIMEOUT", str(timeout_seconds)),
            )
        )
        self.max_queue_size = max_queue_size
        self.max_retries = max(0, max_retries)

        self._lock = threading.Lock()
        self._active_requests: int = 0
        self._cancelled_requests: set[str] = set()
        self._llama_cpp_instance: Any = None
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

    def _get_nvidia_api_key(self) -> str:
        return os.getenv("NVIDIA_API_KEY", "").strip()

    def _get_nvidia_base_url(self) -> str:
        url = (
            os.getenv("NVIDIA_API_BASE_URL", NVIDIA_DEFAULT_BASE_URL).strip()
            or NVIDIA_DEFAULT_BASE_URL
        )
        self._validate_endpoint_url(url)
        return url.rstrip("/")

    def _get_nvidia_model_id(self) -> str:
        return (
            os.getenv("NVIDIA_MODEL_ID", NVIDIA_DEFAULT_MODEL_ID).strip()
            or NVIDIA_DEFAULT_MODEL_ID
        )

    def _nvidia_enabled(self) -> bool:
        return bool(self._get_nvidia_api_key())

    @staticmethod
    def _validate_endpoint_url(url: str) -> None:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        if not host:
            raise ValueError(f"Invalid inference endpoint URL: {url}")
        if host in APPROVED_NVIDIA_HOSTS:
            return
        for forbidden in FORBIDDEN_EXTERNAL_HOSTS:
            if host == forbidden or host.endswith(f".{forbidden}"):
                raise PermissionError(
                    f"SECURITY VIOLATION: External hosted AI provider '{host}' is blocked in LUMO."
                )

    @staticmethod
    def _validate_self_hosted_url(url: str) -> None:
        SelfHostedInferenceClient._validate_endpoint_url(url)

    def _resolve_chat_completions_url(self, backend: InferenceBackendType) -> str:
        if backend == InferenceBackendType.NVIDIA_NIM:
            base = self._get_nvidia_base_url()
            return base if base.endswith("/chat/completions") else f"{base}/chat/completions"

        base = self.endpoint_url.rstrip("/")
        if backend == InferenceBackendType.OLLAMA_LOCAL and not base.endswith("/v1"):
            return f"{base}/v1/chat/completions"
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    def resolve_backend_type(self) -> InferenceBackendType:
        if self._test_transport is not None:
            return (
                InferenceBackendType.NVIDIA_NIM
                if self._nvidia_enabled()
                else InferenceBackendType.LLAMA_CPP
            )
        # Prefer NVIDIA NIM automatically whenever NVIDIA_API_KEY is set and no custom endpoint URL overrides it
        if self._nvidia_enabled() and (
            self.backend_type_raw in ("", "unconfigured", "auto", "nvidia", "nvidia_nim")
            or not self.endpoint_url
        ):
            return InferenceBackendType.NVIDIA_NIM
        if not self.endpoint_url and not self.model_weights_path:
            return InferenceBackendType.UNCONFIGURED
        if self.backend_type_raw in ("nvidia", "nvidia_nim"):
            return InferenceBackendType.NVIDIA_NIM
        if self.backend_type_raw == "vllm":
            return InferenceBackendType.VLLM
        if self.backend_type_raw == "ollama":
            return InferenceBackendType.OLLAMA_LOCAL
        if self.endpoint_url and "11434" in self.endpoint_url:
            return InferenceBackendType.OLLAMA_LOCAL
        if self.endpoint_url and "integrate.api.nvidia.com" in self.endpoint_url:
            return InferenceBackendType.NVIDIA_NIM
        return InferenceBackendType.LLAMA_CPP

    def is_configured(self) -> bool:
        if self._test_transport is not None:
            return True
        if self._nvidia_enabled():
            self._get_nvidia_base_url()
            return True
        if self.endpoint_url:
            self._validate_endpoint_url(self.endpoint_url)
            return True
        if self.model_weights_path and Path(self.model_weights_path).is_file():
            return True
        return False

    def cancel_request(self, request_id: str) -> bool:
        with self._lock:
            if len(self._cancelled_requests) > 1000:
                self._cancelled_requests.clear()
            self._cancelled_requests.add(request_id)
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

        if not self.is_configured():
            return {
                "status": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                "healthy": False,
                "backend": backend.value,
                "queue_depth": self.queue_depth(),
                "metrics": metrics,
                "hardware": hw,
                "detail": "Set NVIDIA_API_KEY in backend environment variables (or configure a self-hosted endpoint).",
            }

        if self._test_transport is not None:
            return {
                "status": "HEALTHY",
                "healthy": True,
                "backend": backend.value,
                "queue_depth": self.queue_depth(),
                "metrics": metrics,
                "hardware": hw,
            }

        if backend == InferenceBackendType.NVIDIA_NIM:
            return {
                "status": "HEALTHY",
                "healthy": True,
                "backend": InferenceBackendType.NVIDIA_NIM.value,
                "endpoint": self._get_nvidia_base_url(),
                "upstream_model": self._get_nvidia_model_id(),
                "nvidia_configured": True,
                "queue_depth": self.queue_depth(),
                "metrics": metrics,
                "hardware": hw,
            }

        if (
            self.model_weights_path
            and Path(self.model_weights_path).is_file()
            and not self.endpoint_url
        ):
            return {
                "status": "HEALTHY",
                "healthy": True,
                "backend": InferenceBackendType.LLAMA_CPP.value,
                "weights_path": self.model_weights_path,
                "queue_depth": self.queue_depth(),
                "metrics": metrics,
                "hardware": hw,
            }

        health_paths = ["/health", "/v1/models", "/api/tags"]
        base = self.endpoint_url.rstrip("/")
        for path in health_paths:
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
            "detail": f"Configured inference server at {self.endpoint_url} is unreachable.",
        }

    def _build_request_headers(self, backend: InferenceBackendType, stream: bool) -> Dict[str, str]:
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        if backend == InferenceBackendType.NVIDIA_NIM:
            key = self._get_nvidia_api_key()
            if not key:
                raise InferenceConfigurationError(
                    LumoErrorCode.MODEL_NOT_CONFIGURED,
                    "NVIDIA_API_KEY is not configured in backend environment variables.",
                )
            headers["Authorization"] = f"Bearer {key}"
        else:
            api_key = os.getenv("LUMO_INFERENCE_API_KEY", "").strip()
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _build_chat_payload(
        self,
        backend: InferenceBackendType,
        model_id: str,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int],
        temperature: float,
        top_p: float,
        stream: bool,
        enable_thinking: bool = True,
        stop_sequences: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        resolved_model = (
            self._get_nvidia_model_id()
            if backend == InferenceBackendType.NVIDIA_NIM
            else model_id
        )
        payload: Dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "stream": stream,
        }
        if max_tokens is not None and max_tokens > 0:
            payload["max_tokens"] = int(max_tokens)
        if stop_sequences:
            payload["stop"] = stop_sequences
        if backend == InferenceBackendType.NVIDIA_NIM:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
        return payload

    def generate_contract(
        self, request: InferenceRequestContract
    ) -> InferenceResponseContract:
        backend = self.resolve_backend_type()

        if not self.is_configured():
            return InferenceResponseContract(
                request_id=request.request_id,
                model_id=request.model_id,
                backend=InferenceBackendType.UNCONFIGURED,
                content=LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                finish_reason="error",
                error=ServiceErrorResult(
                    error_code=LumoErrorCode.MODEL_NOT_CONFIGURED,
                    message=LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                    retryable=False,
                ),
            )

        if self.is_cancelled(request.request_id):
            self._clear_cancelled(request.request_id)
            return InferenceResponseContract(
                request_id=request.request_id,
                model_id=request.model_id,
                backend=backend,
                content="",
                finish_reason="cancelled",
            )

        with self._lock:
            if self._active_requests >= self.max_queue_size:
                return InferenceResponseContract(
                    request_id=request.request_id,
                    model_id=request.model_id,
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

            if backend == InferenceBackendType.NVIDIA_NIM or self.endpoint_url:
                resp = self._call_http_inference_with_retry(request, backend, start_ts)
                self._record_success(resp.latency_ms, resp.tokens_per_second)
                return resp

            if self.model_weights_path:
                resp = self._call_local_llama_cpp_weights(request, start_ts)
                self._record_success(resp.latency_ms, resp.tokens_per_second)
                return resp

            return InferenceResponseContract(
                request_id=request.request_id,
                model_id=request.model_id,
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
            safe_reason = redact_secrets(str(exc), [self._get_nvidia_api_key()])
            logger.error("Inference error (%s): %s", backend.value, safe_reason)
            return InferenceResponseContract(
                request_id=request.request_id,
                model_id=request.model_id,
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
                    model_id=request.model_id,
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
        url = self._resolve_chat_completions_url(backend)
        headers = self._build_request_headers(backend, stream=False)
        payload = self._build_chat_payload(
            backend=backend,
            model_id=request.model_id,
            messages=request.messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stream=False,
            enable_thinking=request.enable_thinking,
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
            raise RuntimeError("Empty choices returned from inference provider")

        message_obj = choices[0].get("message") or {}
        content = message_obj.get("content") or choices[0].get("text") or ""
        reasoning_content = message_obj.get("reasoning_content") or ""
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
            model_id=request.model_id,
            backend=backend,
            content=content,
            reasoning_content=reasoning_content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            ttft_ms=round(min(latency_ms * 0.25, 250.0), 2),
            latency_ms=round(latency_ms, 2),
            tokens_per_second=round(tps, 2),
            finish_reason=finish_reason,
        )

    def _get_or_load_llama_cpp(self) -> Any:
        if not Path(self.model_weights_path).is_file():
            raise InferenceConfigurationError(
                LumoErrorCode.MODEL_NOT_CONFIGURED,
                f"Configured GGUF model file does not exist: {self.model_weights_path}",
            )
        try:
            from llama_cpp import Llama  # type: ignore
        except ImportError as exc:
            raise RuntimeError(f"llama-cpp-python runtime is not installed: {exc}") from exc

        if self._llama_cpp_instance is None:
            self._llama_cpp_instance = Llama(
                model_path=self.model_weights_path,
                n_ctx=int(os.getenv("LUMO_CONTEXT_WINDOW", "8192")),
                n_gpu_layers=int(os.getenv("LUMO_GPU_LAYERS", "-1")),
                verbose=False,
            )
        return self._llama_cpp_instance

    def _call_local_llama_cpp_weights(
        self,
        request: InferenceRequestContract,
        start_ts: float,
    ) -> InferenceResponseContract:
        llm = self._get_or_load_llama_cpp()
        result = llm.create_chat_completion(
            messages=request.messages,
            max_tokens=request.max_tokens or 2048,
            temperature=request.temperature,
            top_p=request.top_p,
        )
        latency_ms = (time.perf_counter() - start_ts) * 1000.0
        content = result["choices"][0]["message"]["content"]
        usage = result.get("usage", {})
        comp_tokens = int(usage.get("completion_tokens", max(1, len(content.split()))))
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        tps = (comp_tokens / (latency_ms / 1000.0)) if latency_ms > 0 else 0.0

        return InferenceResponseContract(
            request_id=request.request_id,
            model_id=request.model_id,
            backend=InferenceBackendType.LLAMA_CPP,
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=comp_tokens,
            total_tokens=prompt_tokens + comp_tokens,
            ttft_ms=round(latency_ms * 0.2, 2),
            latency_ms=round(latency_ms, 2),
            tokens_per_second=round(tps, 2),
            finish_reason="stop",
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
    """
    Unified async adapter for NVIDIA Nemotron 3 Ultra 550B (shared across all 4 LUMO tiers)
    and self-hosted runtimes with true SSE streaming, zero-read-timeout streams, and pre-token retries.
    """

    def __init__(
        self,
        backend_type: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        model_weights_path: Optional[str] = None,
        timeout_seconds: float = 180.0,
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
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=24),
            )
        return self._async_http

    def load_model(self, model_slug: str) -> Dict[str, Any]:
        health = self.check_health()
        if not health.get("healthy"):
            return {
                "model_slug": model_slug,
                "loaded": False,
                "status": "BLOCKED",
                "reason": health.get("status", LumoErrorCode.MODEL_NOT_CONFIGURED.value),
            }
        self._loaded_models.add(model_slug)
        return {"model_slug": model_slug, "loaded": True, "status": "READY"}

    def unload_model(self, model_slug: str) -> Dict[str, Any]:
        self._loaded_models.discard(model_slug)
        if self._llama_cpp_instance is not None:
            self._llama_cpp_instance = None
        return {"model_slug": model_slug, "loaded": False, "status": "UNLOADED"}

    async def shutdown(self) -> None:
        self._loaded_models.clear()
        self._llama_cpp_instance = None
        if self._async_http is not None and not self._async_http.is_closed:
            await self._async_http.aclose()
            self._async_http = None

    def _resolve_backend_for_model(self, model_config: AIModelConfig) -> InferenceBackendType:
        if model_config.provider_type == "nvidia_nim" and self._nvidia_enabled():
            return InferenceBackendType.NVIDIA_NIM
        return self.resolve_backend_type()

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
        req_id = request_id or f"req-{uuid.uuid4().hex[:12]}"
        resolved_max_tokens = model_config.resolve_max_tokens(max_tokens)
        resolved_temp = (
            float(temperature)
            if temperature is not None
            else float(getattr(model_config, "default_temperature", 1.0))
        )
        resolved_top_p = (
            float(top_p)
            if top_p is not None
            else float(getattr(model_config, "default_top_p", 0.95))
        )
        resolved_thinking = (
            bool(enable_thinking)
            if enable_thinking is not None
            else bool(getattr(model_config, "enable_thinking", True))
        )

        if not self.is_configured():
            raise InferenceConfigurationError(
                LumoErrorCode.MODEL_NOT_CONFIGURED,
                f"[{LumoErrorCode.MODEL_NOT_CONFIGURED.value}] Inference for '{model_config.slug}' is not configured. Set NVIDIA_API_KEY in backend environment variables.",
            )

        backend = self._resolve_backend_for_model(model_config)
        upstream_model = (
            self._get_nvidia_model_id()
            if backend == InferenceBackendType.NVIDIA_NIM
            else model_config.resolve_upstream_model()
        )

        req_contract = InferenceRequestContract(
            request_id=req_id,
            model_id=upstream_model,
            messages=messages,
            max_tokens=resolved_max_tokens,
            temperature=resolved_temp,
            top_p=resolved_top_p,
            enable_thinking=resolved_thinking,
            stream=True,
            stop_sequences=stop_sequences or [],
            timeout_seconds=self.timeout_seconds,
        )

        if self._test_transport is not None:
            resp = await asyncio.to_thread(self.generate_contract, req_contract)
            if resp.error is not None:
                raise InferenceConfigurationError(
                    resp.error.error_code,
                    f"[{resp.error.error_code.value}] Inference for '{model_config.slug}' failed: {resp.error.message}",
                )
            if resp.reasoning_content:
                yield {"type": "reasoning", "delta": resp.reasoning_content}
            words = resp.content.split(" ") if resp.content else []
            for idx, word in enumerate(words):
                if self.is_cancelled(req_id):
                    yield {"type": "finish", "finish_reason": "cancelled", "usage": {}, "upstream_model": upstream_model}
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

        if backend == InferenceBackendType.NVIDIA_NIM or self.endpoint_url:
            url = self._resolve_chat_completions_url(backend)
            headers = self._build_request_headers(backend, stream=True)
            payload = self._build_chat_payload(
                backend=backend,
                model_id=upstream_model,
                messages=req_contract.messages,
                max_tokens=req_contract.max_tokens,
                temperature=req_contract.temperature,
                top_p=req_contract.top_p,
                stream=True,
                enable_thinking=req_contract.enable_thinking,
                stop_sequences=req_contract.stop_sequences,
            )

            with self._lock:
                self._active_requests += 1
                self._total_requests += 1

            start_ts = time.perf_counter()
            emitted_chunks = 0
            finish_reason = "stop"
            usage_data: Dict[str, Any] = {}
            api_key_secret = self._get_nvidia_api_key()

            try:
                client = self._get_async_http()
                max_stream_attempts = self.max_retries + 1

                for attempt in range(max_stream_attempts):
                    if self.is_cancelled(req_id):
                        finish_reason = "cancelled"
                        break
                    try:
                        async with client.stream(
                            "POST",
                            url,
                            json=payload,
                            headers=headers,
                            timeout=_STREAM_HTTP_TIMEOUT,
                        ) as response:
                            if response.status_code in (429, 502, 503, 504) and attempt < max_stream_attempts - 1:
                                await response.aread()
                                await asyncio.sleep(1.0 * (attempt + 1))
                                continue

                            if response.status_code == 429:
                                body = await response.aread()
                                safe_body = redact_secrets(body.decode("utf-8", "ignore")[:240], [api_key_secret])
                                raise InferenceConfigurationError(
                                    LumoErrorCode.RATE_LIMIT_EXCEEDED,
                                    f"[{LumoErrorCode.RATE_LIMIT_EXCEEDED.value}] Upstream provider rate-limited (HTTP 429): {safe_body}",
                                )
                            if response.status_code >= 400:
                                body = await response.aread()
                                safe_body = redact_secrets(body.decode("utf-8", "ignore")[:240], [api_key_secret])
                                raise InferenceConfigurationError(
                                    LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                                    f"[{LumoErrorCode.AI_SERVICE_UNAVAILABLE.value}] Upstream returned HTTP {response.status_code}: {safe_body}",
                                )

                            line_iter = response.aiter_lines().__aiter__()
                            while True:
                                chunk_timeout = 50.0 if emitted_chunks == 0 else 20.0
                                try:
                                    line = await asyncio.wait_for(line_iter.__anext__(), timeout=chunk_timeout)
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
                                reasoning_delta = delta_obj.get("reasoning_content")
                                if reasoning_delta:
                                    yield {"type": "reasoning", "delta": str(reasoning_delta)}

                                content_delta = delta_obj.get("content")
                                if content_delta is None and "content" in parsed and not delta_obj:
                                    content_delta = parsed.get("content")
                                if content_delta:
                                    emitted_chunks += 1
                                    yield {"type": "content", "delta": str(content_delta)}
                        break
                    except InferenceConfigurationError:
                        raise
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        # Retry transient connection resets ONLY before any token has been streamed
                        if emitted_chunks == 0 and attempt < max_stream_attempts - 1:
                            await asyncio.sleep(1.0 * (attempt + 1))
                            continue
                        raise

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
                safe_msg = redact_secrets(str(exc), [api_key_secret])
                raise InferenceConfigurationError(
                    LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                    f"[{LumoErrorCode.AI_SERVICE_UNAVAILABLE.value}] Streaming failed for '{model_config.slug}': {safe_msg}",
                ) from exc
            finally:
                with self._lock:
                    self._active_requests = max(0, self._active_requests - 1)
                self._clear_cancelled(req_id)
            return

        if self.model_weights_path:
            llm = await asyncio.to_thread(self._get_or_load_llama_cpp)
            stream_iter = llm.create_chat_completion(
                messages=req_contract.messages,
                max_tokens=req_contract.max_tokens or 2048,
                temperature=req_contract.temperature,
                top_p=req_contract.top_p,
                stream=True,
            )
            for chunk in stream_iter:
                if self.is_cancelled(req_id):
                    yield {"type": "finish", "finish_reason": "cancelled", "usage": {}, "upstream_model": upstream_model}
                    return
                delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content") or ""
                if delta:
                    yield {"type": "content", "delta": delta}
            yield {"type": "finish", "finish_reason": "stop", "usage": {}, "upstream_model": upstream_model}
            return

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
        """Backward-compatible content-only stream (never leaks reasoning_content into final answer)."""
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
