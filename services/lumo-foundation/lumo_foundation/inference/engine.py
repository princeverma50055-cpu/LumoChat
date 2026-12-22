"""Self-hosted local inference engine for LUMO Pro (zero external AI providers)."""

from __future__ import annotations

import gc
import json
import threading
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import torch

from lumo_foundation.checkpointing import (
    CheckpointIntegrityError,
    LumoCheckpointManager,
    verify_checkpoint_directory,
)
from lumo_foundation.hardware import detect_hardware
from lumo_foundation.inference.generation import (
    GenerationConfig,
    GenerationResult,
    generate_tokens,
)
from lumo_foundation.inference.streaming import StreamChunk, stream_generate_tokens
from lumo_foundation.model import LumoProConfig, LumoProForCausalLM
from lumo_foundation.tokenizer import ChatMessage, LumoTokenizer, TokenizerIntegrityError

DevicePreference = Literal["auto", "cpu", "cuda"]


class InferenceStatusCode(str, Enum):
    """Canonical truthful status codes for LUMO Pro local inference readiness."""

    MODEL_READY = "MODEL_READY"
    MODEL_NOT_CONFIGURED = "MODEL_NOT_CONFIGURED"
    MODEL_CHECKPOINT_NOT_FOUND = "MODEL_CHECKPOINT_NOT_FOUND"
    MODEL_NOT_TRAINED = "MODEL_NOT_TRAINED"
    MODEL_CHECKPOINT_CORRUPTED = "MODEL_CHECKPOINT_CORRUPTED"
    INFERENCE_SERVER_UNAVAILABLE = "INFERENCE_SERVER_UNAVAILABLE"


class InferenceError(RuntimeError):
    """Structured error carrying an honest InferenceStatusCode for callers and APIs."""

    def __init__(self, status_code: InferenceStatusCode, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": True,
            "status_code": self.status_code.value,
            "detail": self.message,
        }


@dataclass
class LumoInferenceConfig:
    """Configuration for loading and serving a local LUMO Pro checkpoint."""

    checkpoint_path: str | None = None
    tokenizer_path: str | None = None
    device: DevicePreference = "auto"
    dtype: Literal["auto", "float32", "bfloat16", "float16"] = "auto"
    require_trained_checkpoint: bool = True
    verify_checksums: bool = True
    default_max_new_tokens: int = 256
    min_free_memory_margin_gb: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelStatus:
    """Honest runtime status snapshot returned by get_model_status()."""

    model_id: str
    status_code: str
    available: bool
    loaded: bool
    trained: bool
    checkpoint_step: int | None
    device: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelMetadata:
    """Truthful capability and artifact metadata returned by get_model_metadata()."""

    model_id: str
    model_version: str
    architecture: str
    parameter_count: int | None
    context_window: int | None
    max_generation_length: int
    tokenizer_version: str | None
    tokenizer_sha256: str | None
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    checkpoint_status: str
    training_status: str
    availability_status: str
    device: str | None
    dtype: str | None
    supported_capabilities: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LumoInferenceEngine:
    """Stable internal inference interface for self-hosted LUMO Pro checkpoints.

    Exposes:
      - load_model()
      - unload_model()
      - generate()
      - generate_stream()
      - get_model_status()
      - get_model_metadata()

    Never calls any external AI provider and never downloads third-party pretrained weights.
    """

    def __init__(self, config: LumoInferenceConfig | None = None) -> None:
        self.config = config or LumoInferenceConfig()
        self._lock = threading.RLock()

        self._model: LumoProForCausalLM | None = None
        self._tokenizer: LumoTokenizer | None = None
        self._device: torch.device | None = None
        self._dtype_name: str | None = None
        self._checkpoint_dir: Path | None = None
        self._checkpoint_sha256: str | None = None
        self._checkpoint_step: int | None = None
        self._trained: bool = False
        self._status_code: InferenceStatusCode = (
            InferenceStatusCode.MODEL_NOT_CONFIGURED
            if not self.config.checkpoint_path
            else InferenceStatusCode.MODEL_CHECKPOINT_NOT_FOUND
        )
        self._status_detail: str = (
            "No local LUMO Pro checkpoint path is configured."
            if not self.config.checkpoint_path
            else "Checkpoint configured but not loaded yet. Call load_model()."
        )

    def _select_device_and_dtype(self) -> tuple[torch.device, torch.dtype, str]:
        hw = detect_hardware()
        if self.config.device == "cuda":
            if not hw.cuda_available:
                raise InferenceError(
                    InferenceStatusCode.INFERENCE_SERVER_UNAVAILABLE,
                    "CUDA inference requested, but no CUDA GPU is available on this host.",
                )
            device = torch.device("cuda:0")
        elif self.config.device == "cpu":
            device = torch.device("cpu")
        else:
            device = torch.device("cuda:0" if hw.cuda_available else "cpu")

        if self.config.dtype == "float32":
            return device, torch.float32, "float32"
        if self.config.dtype == "bfloat16":
            return device, torch.bfloat16, "bfloat16"
        if self.config.dtype == "float16":
            if device.type != "cuda":
                raise InferenceError(
                    InferenceStatusCode.INFERENCE_SERVER_UNAVAILABLE,
                    "float16 inference is only supported on CUDA devices.",
                )
            return device, torch.float16, "float16"

        # auto dtype selection
        if device.type == "cuda":
            if "bf16" in hw.supported_precisions:
                return device, torch.bfloat16, "bfloat16"
            return device, torch.float16, "float16"
        return device, torch.float32, "float32"

    def _check_memory_headroom(
        self,
        model_cfg: LumoProConfig,
        device: torch.device,
        torch_dtype: torch.dtype,
    ) -> None:
        bytes_per_param = 2 if torch_dtype in {torch.bfloat16, torch.float16} else 4
        est_gb = (model_cfg.estimate_parameter_count() * bytes_per_param) / (1024.0 ** 3)
        required_gb = est_gb + self.config.min_free_memory_margin_gb
        hw = detect_hardware()

        if device.type == "cuda" and hw.gpus:
            free_bytes, _ = torch.cuda.mem_get_info(device)
            free_gb = free_bytes / (1024.0 ** 3)
            if free_gb < required_gb:
                raise InferenceError(
                    InferenceStatusCode.INFERENCE_SERVER_UNAVAILABLE,
                    f"Insufficient GPU VRAM to load LUMO Pro: need ~{required_gb:.2f} GB, "
                    f"only {free_gb:.2f} GB free on {hw.gpus[0].name}.",
                )
        elif device.type == "cpu" and hw.ram_available_gb is not None:
            if hw.ram_available_gb < required_gb:
                raise InferenceError(
                    InferenceStatusCode.INFERENCE_SERVER_UNAVAILABLE,
                    f"Insufficient host RAM to load LUMO Pro: need ~{required_gb:.2f} GB, "
                    f"only {hw.ram_available_gb:.2f} GB available.",
                )

    def _resolve_tokenizer_dir(self, ckpt_dir: Path, tokenizer_path: str | None) -> Path:
        if tokenizer_path:
            tok = Path(tokenizer_path).resolve()
            if not tok.is_dir():
                raise InferenceError(
                    InferenceStatusCode.MODEL_CHECKPOINT_NOT_FOUND,
                    f"Configured tokenizer directory not found: {tok}",
                )
            return tok

        embedded = (ckpt_dir / "tokenizer").resolve()
        if embedded.is_dir():
            return embedded

        raise InferenceError(
            InferenceStatusCode.MODEL_NOT_CONFIGURED,
            "No tokenizer_path configured and no embedded tokenizer/ folder found inside checkpoint.",
        )

    def load_model(
        self,
        checkpoint_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
    ) -> ModelStatus:
        """Verify and load our local LUMO Pro checkpoint and tokenizer into memory."""
        with self._lock:
            target_ckpt = str(checkpoint_path) if checkpoint_path is not None else self.config.checkpoint_path
            target_tok = str(tokenizer_path) if tokenizer_path is not None else self.config.tokenizer_path

            if not target_ckpt:
                self._status_code = InferenceStatusCode.MODEL_NOT_CONFIGURED
                self._status_detail = "No local LUMO Pro checkpoint path configured."
                raise InferenceError(self._status_code, self._status_detail)

            ckpt_dir = Path(target_ckpt).resolve()
            if not ckpt_dir.is_dir():
                self._status_code = InferenceStatusCode.MODEL_CHECKPOINT_NOT_FOUND
                self._status_detail = f"LUMO Pro checkpoint directory not found: {ckpt_dir}"
                raise InferenceError(self._status_code, self._status_detail)

            # Detect initialized-but-untrained checkpoints honestly
            init_manifest = ckpt_dir / "init_manifest.json"
            ckpt_manifest_path = ckpt_dir / "checkpoint_manifest.json"
            if init_manifest.is_file() and not ckpt_manifest_path.is_file():
                self._status_code = InferenceStatusCode.MODEL_NOT_TRAINED
                self._status_detail = (
                    f"Directory {ckpt_dir} contains an untrained random initialization (step 0). "
                    "Run pretraining before serving inference."
                )
                raise InferenceError(self._status_code, self._status_detail)

            # 1. Verify checkpoint SHA-256 and tensor finiteness
            try:
                verification = verify_checkpoint_directory(
                    ckpt_dir,
                    check_tensor_finiteness=self.config.verify_checksums,
                    require_training_state=False,
                )
            except CheckpointIntegrityError as exc:
                self._status_code = InferenceStatusCode.MODEL_CHECKPOINT_CORRUPTED
                self._status_detail = str(exc)
                raise InferenceError(self._status_code, self._status_detail) from exc

            if self.config.require_trained_checkpoint and verification.global_step <= 0:
                self._status_code = InferenceStatusCode.MODEL_NOT_TRAINED
                self._status_detail = (
                    f"Checkpoint at {ckpt_dir} has global_step={verification.global_step} (untrained). "
                    "Train the model or set require_trained_checkpoint=False for smoke testing."
                )
                raise InferenceError(self._status_code, self._status_detail)

            # 2. Load and verify matching LUMO tokenizer
            tok_dir = self._resolve_tokenizer_dir(ckpt_dir, target_tok)
            try:
                tokenizer = LumoTokenizer.load(tok_dir, verify_checksums=self.config.verify_checksums)
            except (TokenizerIntegrityError, FileNotFoundError, ValueError) as exc:
                self._status_code = InferenceStatusCode.MODEL_CHECKPOINT_CORRUPTED
                self._status_detail = f"Tokenizer verification failed: {exc}"
                raise InferenceError(self._status_code, self._status_detail) from exc

            if verification.tokenizer_sha256 and verification.tokenizer_sha256 != tokenizer.master_sha256:
                self._status_code = InferenceStatusCode.MODEL_CHECKPOINT_CORRUPTED
                self._status_detail = (
                    "Tokenizer SHA-256 mismatch between checkpoint manifest and loaded tokenizer."
                )
                raise InferenceError(self._status_code, self._status_detail)

            # 3. Validate model config & memory headroom
            model_cfg = LumoProConfig.load(ckpt_dir / "model_config.json")
            tokenizer.validate_model_compatibility(model_cfg)
            device, torch_dtype, dtype_name = self._select_device_and_dtype()
            self._check_memory_headroom(model_cfg, device, torch_dtype)

            # 4. Instantiate model and load verified safetensors weights
            model = LumoProForCausalLM(model_cfg)
            loader = LumoCheckpointManager(ckpt_dir.parent)
            loader.load_checkpoint(
                target=ckpt_dir,
                model=model,
                map_location="cpu",
                restore_rng=False,
                verify_integrity=False,  # Already verified above
            )
            model.to(device=device, dtype=torch_dtype)
            model.eval()

            # Replace any previously loaded model cleanly
            self.unload_model()
            self._model = model
            self._tokenizer = tokenizer
            self._device = device
            self._dtype_name = dtype_name
            self._checkpoint_dir = ckpt_dir
            self._checkpoint_sha256 = verification.master_sha256
            self._checkpoint_step = verification.global_step
            self._trained = verification.global_step > 0
            self._status_code = InferenceStatusCode.MODEL_READY
            self._status_detail = (
                f"LUMO Pro loaded locally from {ckpt_dir.name} on {device} ({dtype_name})."
            )
            self.config.checkpoint_path = str(ckpt_dir)
            self.config.tokenizer_path = str(tok_dir)
            return self.get_model_status()

    def unload_model(self) -> ModelStatus:
        """Unload model weights and release host/GPU memory cleanly."""
        with self._lock:
            was_cuda = self._device is not None and self._device.type == "cuda"
            self._model = None
            self._tokenizer = None
            self._device = None
            self._dtype_name = None
            self._checkpoint_sha256 = None
            self._checkpoint_step = None
            self._trained = False
            gc.collect()
            if was_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()

            if self.config.checkpoint_path:
                self._status_code = InferenceStatusCode.INFERENCE_SERVER_UNAVAILABLE
                self._status_detail = "LUMO Pro model is unloaded. Call load_model() to serve."
            else:
                self._status_code = InferenceStatusCode.MODEL_NOT_CONFIGURED
                self._status_detail = "No local LUMO Pro checkpoint path configured."
            return self.get_model_status()

    def _require_loaded(self) -> tuple[LumoProForCausalLM, LumoTokenizer, torch.device]:
        if self._model is None or self._tokenizer is None or self._device is None:
            raise InferenceError(self._status_code, self._status_detail)
        return self._model, self._tokenizer, self._device

    def _prepare_prompt_ids(
        self,
        tokenizer: LumoTokenizer,
        prompt: str | None = None,
        messages: list[ChatMessage] | list[dict[str, str]] | None = None,
    ) -> list[int]:
        if messages is not None and prompt is not None:
            raise ValueError("Provide either 'prompt' or 'messages', not both.")
        if messages is not None:
            formatted = tokenizer.format_chat(messages, add_generation_prompt=True)
            return tokenizer.encode(formatted, add_bos=False, add_eos=False)
        if prompt is not None:
            if not prompt.strip():
                raise ValueError("Prompt must be non-empty.")
            return tokenizer.encode(prompt, add_bos=True, add_eos=False)
        raise ValueError("Either 'prompt' or 'messages' must be provided.")

    def generate(
        self,
        prompt: str | None = None,
        messages: list[ChatMessage] | list[dict[str, str]] | None = None,
        generation_config: GenerationConfig | None = None,
        cancel_event: threading.Event | None = None,
    ) -> GenerationResult:
        """Generate a complete response synchronously from our local LUMO Pro model."""
        with self._lock:
            model, tokenizer, device = self._require_loaded()
            cfg = generation_config or GenerationConfig(
                max_new_tokens=self.config.default_max_new_tokens
            )
            prompt_ids = self._prepare_prompt_ids(tokenizer, prompt=prompt, messages=messages)
            return generate_tokens(
                model=model,
                tokenizer=tokenizer,
                prompt_ids=prompt_ids,
                config=cfg,
                device=device,
                cancel_event=cancel_event,
            )

    def generate_stream(
        self,
        prompt: str | None = None,
        messages: list[ChatMessage] | list[dict[str, str]] | None = None,
        generation_config: GenerationConfig | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[StreamChunk]:
        """Yield incremental UTF-8 safe StreamChunk events from our local LUMO Pro model."""
        # Lock during model execution so weights cannot be unloaded mid-stream
        with self._lock:
            model, tokenizer, device = self._require_loaded()
            cfg = generation_config or GenerationConfig(
                max_new_tokens=self.config.default_max_new_tokens
            )
            prompt_ids = self._prepare_prompt_ids(tokenizer, prompt=prompt, messages=messages)
            yield from stream_generate_tokens(
                model=model,
                tokenizer=tokenizer,
                prompt_ids=prompt_ids,
                config=cfg,
                device=device,
                cancel_event=cancel_event,
            )

    def get_model_status(self) -> ModelStatus:
        """Return honest current readiness and availability status."""
        with self._lock:
            loaded = self._model is not None and self._tokenizer is not None
            return ModelStatus(
                model_id="lumo-pro",
                status_code=self._status_code.value,
                available=(loaded and self._status_code == InferenceStatusCode.MODEL_READY),
                loaded=loaded,
                trained=self._trained,
                checkpoint_step=self._checkpoint_step,
                device=str(self._device) if self._device is not None else None,
                detail=self._status_detail,
            )

    def get_model_metadata(self) -> ModelMetadata:
        """Return truthful architecture, tokenizer, checkpoint, and capability metadata."""
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                cfg = self._model.config
                training_status = "trained" if self._trained else "initialized_untrained"
                ckpt_status = "verified_loaded"
                return ModelMetadata(
                    model_id=cfg.model_id,
                    model_version=f"{cfg.architecture_version}-step-{self._checkpoint_step or 0}",
                    architecture=cfg.architecture_version,
                    parameter_count=cfg.estimate_parameter_count(),
                    context_window=cfg.max_position_embeddings,
                    max_generation_length=min(
                        self.config.default_max_new_tokens,
                        max(1, cfg.max_position_embeddings - 1),
                    ),
                    tokenizer_version=self._tokenizer.tokenizer_version,
                    tokenizer_sha256=self._tokenizer.master_sha256,
                    checkpoint_path=str(self._checkpoint_dir) if self._checkpoint_dir else None,
                    checkpoint_sha256=self._checkpoint_sha256,
                    checkpoint_status=ckpt_status,
                    training_status=training_status,
                    availability_status=self._status_code.value,
                    device=str(self._device) if self._device else None,
                    dtype=self._dtype_name,
                    supported_capabilities=["text_generation", "streaming_chat"],
                )

            return ModelMetadata(
                model_id="lumo-pro",
                model_version="unloaded",
                architecture="lumo-pro-v1",
                parameter_count=None,
                context_window=None,
                max_generation_length=self.config.default_max_new_tokens,
                tokenizer_version=None,
                tokenizer_sha256=None,
                checkpoint_path=self.config.checkpoint_path,
                checkpoint_sha256=None,
                checkpoint_status="not_loaded",
                training_status="unverified",
                availability_status=self._status_code.value,
                device=None,
                dtype=None,
                supported_capabilities=[],
            )
