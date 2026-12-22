"""First-party internal LUMO Pro inference adapter for the FastAPI backend.

Connects the Backend API (BODY) to our self-hosted LUMO Pro Foundation Model (BRAIN)
without calling any external third-party AI inference provider.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from app.core.config import get_settings

logger = logging.getLogger("lumo.ai.lumo_adapter")

OFFICIAL_MODEL_ID = "lumo-pro"


class LumoInferenceUnavailableError(RuntimeError):
    """Structured error carrying an honest LUMO Pro status code (never fabricates replies)."""

    def __init__(self, status_code: str, message: str, http_status: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.http_status = http_status

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error": True,
            "model_id": OFFICIAL_MODEL_ID,
            "status_code": self.status_code,
            "detail": self.message,
        }


@dataclass(frozen=True)
class AdapterGenerationMetrics:
    model_slug: str
    upstream_model: str
    provider_type: str
    prompt_tokens: int
    completion_tokens: int
    estimated_tokens: int
    reasoning_tokens: int
    ttft_ms: float
    total_latency_ms: float
    tokens_per_sec: float
    continuation_count: int
    finish_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _ensure_foundation_package_on_path() -> None:
    """Locate `services/lumo-foundation` in the monorepo if not pip-installed."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "services" / "lumo-foundation"
        if (candidate / "lumo_foundation").is_dir():
            cand_str = str(candidate)
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            return


class LumoBackendInferenceAdapter:
    """Thread-safe, async-friendly FastAPI bridge to `LumoInferenceEngine`."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._engine_lock = threading.RLock()
        self._cancel_events: Dict[str, threading.Event] = {}
        self._cancel_lock = threading.Lock()
        self._import_error: Optional[str] = None
        self._foundation_modules: Optional[Dict[str, Any]] = None

    def _load_foundation_modules(self) -> Optional[Dict[str, Any]]:
        if self._foundation_modules is not None:
            return self._foundation_modules
        _ensure_foundation_package_on_path()
        try:
            from lumo_foundation.inference import (
                GenerationConfig,
                InferenceError,
                InferenceStatusCode,
                LumoInferenceConfig,
                LumoInferenceEngine,
            )

            self._foundation_modules = {
                "GenerationConfig": GenerationConfig,
                "InferenceError": InferenceError,
                "InferenceStatusCode": InferenceStatusCode,
                "LumoInferenceConfig": LumoInferenceConfig,
                "LumoInferenceEngine": LumoInferenceEngine,
            }
            self._import_error = None
            return self._foundation_modules
        except Exception as exc:
            self._import_error = f"{type(exc).__name__}: {exc}"
            return None

    def _resolve_config_paths(self) -> tuple[str, str]:
        settings = get_settings()
        ckpt = (
            os.getenv("LUMO_PRO_CHECKPOINT_PATH", "").strip()
            or settings.LUMO_PRO_CHECKPOINT_PATH.strip()
        )
        tok = (
            os.getenv("LUMO_PRO_TOKENIZER_PATH", "").strip()
            or settings.LUMO_PRO_TOKENIZER_PATH.strip()
        )
        return ckpt, tok

    def _get_or_create_engine(self) -> Any:
        mods = self._load_foundation_modules()
        if mods is None:
            raise LumoInferenceUnavailableError(
                status_code="INFERENCE_SERVER_UNAVAILABLE",
                message=(
                    "Self-hosted LUMO foundation inference runtime (PyTorch / lumo-foundation) "
                    f"is not installed in this backend environment ({self._import_error})."
                ),
            )

        with self._engine_lock:
            ckpt_path, tok_path = self._resolve_config_paths()
            if self._engine is None:
                settings = get_settings()
                cfg = mods["LumoInferenceConfig"](
                    checkpoint_path=ckpt_path or None,
                    tokenizer_path=tok_path or None,
                    device=os.getenv("LUMO_PRO_DEVICE", settings.LUMO_PRO_DEVICE).strip() or "auto",
                    dtype=os.getenv("LUMO_PRO_DTYPE", settings.LUMO_PRO_DTYPE).strip() or "auto",
                    require_trained_checkpoint=settings.LUMO_PRO_REQUIRE_TRAINED,
                    verify_checksums=settings.LUMO_PRO_VERIFY_CHECKSUMS,
                    default_max_new_tokens=settings.LUMO_PRO_DEFAULT_MAX_TOKENS,
                )
                self._engine = mods["LumoInferenceEngine"](cfg)
            return self._engine

    def load_model(
        self,
        checkpoint_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Explicitly load a verified local LUMO Pro checkpoint into memory."""
        mods = self._load_foundation_modules()
        engine = self._get_or_create_engine()
        assert mods is not None

        ckpt, tok = self._resolve_config_paths()
        target_ckpt = checkpoint_path if checkpoint_path is not None else (ckpt or None)
        target_tok = tokenizer_path if tokenizer_path is not None else (tok or None)

        try:
            status_obj = engine.load_model(
                checkpoint_path=target_ckpt,
                tokenizer_path=target_tok,
            )
            logger.info(
                "lumo_pro_model_loaded checkpoint=%s step=%s device=%s",
                target_ckpt,
                status_obj.checkpoint_step,
                status_obj.device,
            )
            return status_obj.to_dict()
        except mods["InferenceError"] as exc:
            logger.warning("lumo_pro_load_failed code=%s detail=%s", exc.status_code.value, exc.message)
            raise LumoInferenceUnavailableError(
                status_code=exc.status_code.value,
                message=exc.message,
                http_status=503,
            ) from exc

    def unload_model(self) -> Dict[str, Any]:
        """Unload local model weights from RAM/VRAM cleanly."""
        with self._engine_lock:
            if self._engine is None:
                return self.get_model_status()
            status_obj = self._engine.unload_model()
            logger.info("lumo_pro_model_unloaded status=%s", status_obj.status_code)
            return status_obj.to_dict()

    def ensure_ready_or_raise(self) -> Any:
        """Ensure a verified local checkpoint is loaded; attempt lazy load if configured."""
        engine = self._get_or_create_engine()
        status_obj = engine.get_model_status()
        if status_obj.available:
            return engine

        ckpt_path, tok_path = self._resolve_config_paths()
        if not ckpt_path:
            raise LumoInferenceUnavailableError(
                status_code="MODEL_NOT_CONFIGURED",
                message=(
                    "LUMO Pro local checkpoint is not configured. Train LUMO Pro and set "
                    "LUMO_PRO_CHECKPOINT_PATH to a verified local checkpoint directory."
                ),
            )

        self.load_model(checkpoint_path=ckpt_path, tokenizer_path=tok_path or None)
        return engine

    def get_model_status(self) -> Dict[str, Any]:
        """Return truthful readiness status without throwing or fabricating availability."""
        ckpt_path, _ = self._resolve_config_paths()
        mods = self._load_foundation_modules()
        if mods is None:
            return {
                "model_id": OFFICIAL_MODEL_ID,
                "status_code": "INFERENCE_SERVER_UNAVAILABLE",
                "available": False,
                "loaded": False,
                "trained": False,
                "checkpoint_step": None,
                "device": None,
                "detail": (
                    "Self-hosted LUMO inference runtime is unavailable in this environment "
                    f"({self._import_error})."
                ),
            }

        with self._engine_lock:
            if self._engine is not None:
                return self._engine.get_model_status().to_dict()

        if not ckpt_path:
            return {
                "model_id": OFFICIAL_MODEL_ID,
                "status_code": "MODEL_NOT_CONFIGURED",
                "available": False,
                "loaded": False,
                "trained": False,
                "checkpoint_step": None,
                "device": None,
                "detail": "LUMO_PRO_CHECKPOINT_PATH is not set.",
            }

        ckpt_dir = Path(ckpt_path).resolve()
        if not ckpt_dir.is_dir():
            return {
                "model_id": OFFICIAL_MODEL_ID,
                "status_code": "MODEL_CHECKPOINT_NOT_FOUND",
                "available": False,
                "loaded": False,
                "trained": False,
                "checkpoint_step": None,
                "device": None,
                "detail": f"Configured checkpoint directory does not exist: {ckpt_dir}",
            }

        if (ckpt_dir / "init_manifest.json").is_file() and not (ckpt_dir / "checkpoint_manifest.json").is_file():
            return {
                "model_id": OFFICIAL_MODEL_ID,
                "status_code": "MODEL_NOT_TRAINED",
                "available": False,
                "loaded": False,
                "trained": False,
                "checkpoint_step": 0,
                "device": None,
                "detail": "Checkpoint directory contains an untrained step-0 initialization.",
            }

        return {
            "model_id": OFFICIAL_MODEL_ID,
            "status_code": "INFERENCE_SERVER_UNAVAILABLE",
            "available": False,
            "loaded": False,
            "trained": False,
            "checkpoint_step": None,
            "device": None,
            "detail": "Checkpoint path exists on disk but is not loaded into memory yet.",
        }

    def get_model_metadata(self) -> Dict[str, Any]:
        """Return truthful architecture, tokenizer, checkpoint, and capability metadata."""
        status_doc = self.get_model_status()
        with self._engine_lock:
            if self._engine is not None:
                return self._engine.get_model_metadata().to_dict()

        settings = get_settings()
        return {
            "model_id": OFFICIAL_MODEL_ID,
            "model_version": "unloaded",
            "architecture": "lumo-pro-v1",
            "parameter_count": None,
            "context_window": None,
            "max_generation_length": settings.LUMO_PRO_DEFAULT_MAX_TOKENS,
            "tokenizer_version": None,
            "tokenizer_sha256": None,
            "checkpoint_path": settings.LUMO_PRO_CHECKPOINT_PATH or None,
            "checkpoint_sha256": None,
            "checkpoint_status": "not_loaded",
            "training_status": "untrained" if status_doc["status_code"] == "MODEL_NOT_TRAINED" else "unverified",
            "availability_status": status_doc["status_code"],
            "device": None,
            "dtype": None,
            "supported_capabilities": [],
        }

    def _register_cancel_event(self, request_id: str) -> threading.Event:
        ev = threading.Event()
        with self._cancel_lock:
            self._cancel_events[request_id] = ev
        return ev

    def _release_cancel_event(self, request_id: str) -> None:
        with self._cancel_lock:
            self._cancel_events.pop(request_id, None)

    def cancel_request(self, request_id: str) -> bool:
        """Signal an in-flight local generation or stream to halt cleanly."""
        with self._cancel_lock:
            ev = self._cancel_events.get(request_id)
            if ev is not None:
                ev.set()
                return True
        return False

    def _build_gen_config(
        self,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stop_sequences: Optional[List[str]] = None,
        timeout_sec: Optional[float] = None,
    ) -> Any:
        mods = self._load_foundation_modules()
        assert mods is not None
        settings = get_settings()
        return mods["GenerationConfig"](
            max_new_tokens=max_tokens if (max_tokens is not None and max_tokens > 0) else settings.LUMO_PRO_DEFAULT_MAX_TOKENS,
            temperature=0.7 if temperature is None else float(temperature),
            top_k=50 if top_k is None else int(top_k),
            top_p=0.9 if top_p is None else float(top_p),
            repetition_penalty=1.1 if repetition_penalty is None else float(repetition_penalty),
            stop_sequences=list(stop_sequences or []),
            use_kv_cache=True,
            timeout_sec=timeout_sec if timeout_sec is not None else settings.LUMO_PRO_REQUEST_TIMEOUT_SECONDS,
        )

    async def generate(
        self,
        *,
        messages: List[Dict[str, str]],
        request_id: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stop_sequences: Optional[List[str]] = None,
        timeout_sec: Optional[float] = None,
    ) -> tuple[str, AdapterGenerationMetrics]:
        """Execute synchronous local LUMO Pro generation inside a worker thread."""
        mods = self._load_foundation_modules()
        engine = await asyncio.to_thread(self.ensure_ready_or_raise)
        assert mods is not None

        gen_cfg = self._build_gen_config(
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_sequences=stop_sequences,
            timeout_sec=timeout_sec,
        )
        cancel_ev = self._register_cancel_event(request_id)

        try:
            result = await asyncio.to_thread(
                engine.generate,
                None,
                messages,
                gen_cfg,
                cancel_ev,
            )
            meta = engine.get_model_metadata()
            metrics = AdapterGenerationMetrics(
                model_slug=OFFICIAL_MODEL_ID,
                upstream_model=meta.model_version,
                provider_type="local_lumo_foundation",
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                estimated_tokens=result.completion_tokens,
                reasoning_tokens=0,
                ttft_ms=result.ttft_ms,
                total_latency_ms=result.total_latency_ms,
                tokens_per_sec=result.tokens_per_sec,
                continuation_count=0,
                finish_reason=result.finish_reason,
            )
            logger.info(
                "lumo_pro_generate_complete request_id=%s prompt_tokens=%d completion_tokens=%d latency_ms=%.1f finish=%s",
                request_id,
                result.prompt_tokens,
                result.completion_tokens,
                result.total_latency_ms,
                result.finish_reason,
            )
            return result.text, metrics
        except mods["InferenceError"] as exc:
            raise LumoInferenceUnavailableError(exc.status_code.value, exc.message, 503) from exc
        finally:
            self._release_cancel_event(request_id)

    async def generate_stream(
        self,
        *,
        messages: List[Dict[str, str]],
        request_id: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stop_sequences: Optional[List[str]] = None,
        timeout_sec: Optional[float] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream local LUMO Pro tokens asynchronously without blocking the FastAPI event loop."""
        mods = self._load_foundation_modules()
        engine = await asyncio.to_thread(self.ensure_ready_or_raise)
        assert mods is not None

        gen_cfg = self._build_gen_config(
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_sequences=stop_sequences,
            timeout_sec=timeout_sec,
        )
        cancel_ev = self._register_cancel_event(request_id)
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()

        def _producer() -> None:
            try:
                for chunk in engine.generate_stream(
                    prompt=None,
                    messages=messages,
                    generation_config=gen_cfg,
                    cancel_event=cancel_ev,
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, ("chunk", chunk))
                loop.call_soon_threadsafe(queue.put_nowait, ("eof", None))
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))

        worker = threading.Thread(target=_producer, name=f"lumo-stream-{request_id}", daemon=True)
        worker.start()

        meta = engine.get_model_metadata()
        full_parts: List[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        finish_reason = "stop"

        try:
            yield {
                "event": "meta",
                "data": {
                    "request_id": request_id,
                    "model_slug": OFFICIAL_MODEL_ID,
                    "model_version": meta.model_version,
                    "provider_type": "local_lumo_foundation",
                },
            }

            while True:
                kind, payload = await queue.get()
                if kind == "eof":
                    break
                if kind == "error":
                    if isinstance(payload, mods["InferenceError"]):
                        raise LumoInferenceUnavailableError(
                            payload.status_code.value, payload.message, 503
                        )
                    raise payload

                chunk = payload
                prompt_tokens = chunk.prompt_tokens
                completion_tokens = chunk.completion_tokens
                if chunk.delta:
                    full_parts.append(chunk.delta)
                    yield {
                        "event": "token",
                        "data": {
                            "delta": chunk.delta,
                            "request_id": request_id,
                        },
                    }
                if chunk.done:
                    finish_reason = chunk.finish_reason or "stop"
                    break

            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            yield {
                "event": "done",
                "data": {
                    "request_id": request_id,
                    "model_slug": OFFICIAL_MODEL_ID,
                    "upstream_model": meta.model_version,
                    "full_text": "".join(full_parts),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "estimated_tokens": completion_tokens,
                    "reasoning_tokens": 0,
                    "total_latency_ms": total_ms,
                    "continuation_count": 0,
                    "finish_reason": finish_reason,
                },
            }
        finally:
            cancel_ev.set()
            self._release_cancel_event(request_id)


lumo_inference_adapter = LumoBackendInferenceAdapter()
