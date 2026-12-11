from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import importlib.util
import io
import json
import logging
import os
import re
import struct
import time
from typing import Any, AsyncGenerator, Dict, List, Literal, Optional, Tuple
import uuid

import httpx

from app.ai.client import InferenceConfigurationError, ai_client, redact_secrets
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.vision_debugger")

VisionDebugMode = Literal["error_fix", "ui_to_code", "ui_audit", "diagram_to_arch"]
VALID_VISION_MODES = {"error_fix", "ui_to_code", "ui_audit", "diagram_to_arch"}
DEFAULT_NVIDIA_VISION_MODEL_ID = "meta/llama-3.2-90b-vision-instruct"
STREAM_TIMEOUT = httpx.Timeout(connect=15.0, read=None, write=30.0, pool=15.0)

MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB decoded limit
_DATA_URL_RE = re.compile(
    r"^data:(image/(?:png|jpeg|jpg|webp));base64,([A-Za-z0-9+/=\r\n]+)$",
    re.IGNORECASE,
)

_ERROR_SIGNATURES: List[Tuple[str, str, re.Pattern[str], str]] = [
    (
        "FASTAPI_422",
        "FastAPI 422 Unprocessable Entity",
        re.compile(r"\b422\b|Unprocessable Entity|validation error", re.IGNORECASE),
        "Check Pydantic request schema field names, enum literals, and JSON Content-Type header.",
    ),
    (
        "NEXT_HYDRATION",
        "React / Next.js Hydration Mismatch",
        re.compile(r"Hydration failed|Text content does not match|did not match", re.IGNORECASE),
        "Ensure browser-only APIs (window, localStorage, Date.now) run inside useEffect.",
    ),
    (
        "CORS_BLOCKED",
        "CORS Policy / Preflight Blocked",
        re.compile(r"Access-Control-Allow-Origin|CORS policy|preflight", re.IGNORECASE),
        "Verify CORS_ALLOWED_ORIGINS on FastAPI includes your frontend origin and allowed headers.",
    ),
    (
        "TS_TYPE_ERROR",
        "TypeScript Compilation / Type Error",
        re.compile(r"TS\d{4}:|Type '.*' is not assignable to type|Property '.*' does not exist", re.IGNORECASE),
        "Align prop/interface definitions or narrow union types before property access.",
    ),
    (
        "DB_CONNECTION_OR_VECTOR",
        "PostgreSQL / pgvector Error",
        re.compile(r"psycopg|asyncpg|pgvector|relation .* does not exist|connection refused", re.IGNORECASE),
        "Verify DATABASE_URL, SSL mode, and CREATE EXTENSION IF NOT EXISTS vector.",
    ),
]


@dataclass
class ImageTelemetry:
    mime_type: str
    width: int
    height: int
    byte_size: int
    size_kb: float
    aspect_ratio: str
    ocr_text: str = ""
    detected_signatures: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mime_type": self.mime_type,
            "width": self.width,
            "height": self.height,
            "byte_size": self.byte_size,
            "size_kb": self.size_kb,
            "aspect_ratio": self.aspect_ratio,
            "ocr_text": self.ocr_text[:1200],
            "detected_signatures": self.detected_signatures,
        }


def _parse_png_dimensions(raw: bytes) -> Tuple[int, int]:
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG header.")
    width, height = struct.unpack(">II", raw[16:24])
    return int(width), int(height)


def _parse_jpeg_dimensions(raw: bytes) -> Tuple[int, int]:
    if len(raw) < 4 or raw[:2] != b"\xff\xd8":
        raise ValueError("Invalid JPEG header.")
    idx = 2
    total = len(raw)
    while idx + 4 < total:
        if raw[idx] != 0xFF:
            idx += 1
            continue
        marker = raw[idx + 1]
        idx += 2
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if idx + 2 > total:
            break
        seg_len = struct.unpack(">H", raw[idx : idx + 2])[0]
        if seg_len < 2 or idx + seg_len > total:
            break
        if marker in (0xC0, 0xC1, 0xC2, 0xC3):
            if idx + 7 <= total:
                height, width = struct.unpack(">HH", raw[idx + 3 : idx + 7])
                return int(width), int(height)
        idx += seg_len
    return 0, 0


def _parse_webp_dimensions(raw: bytes) -> Tuple[int, int]:
    if len(raw) < 30 or raw[:4] != b"RIFF" or raw != b"WEBP":
        raise ValueError("Invalid WEBP header.")
    chunk_type = raw
    if chunk_type == b"VP8X" and len(raw) >= 30:
        w = 1 + int.from_bytes(raw, "little")
        h = 1 + int.from_bytes(raw, "little")
        return w, h
    if chunk_type == b"VP8 " and len(raw) >= 30:
        w = struct.unpack("<H", raw)[0] & 0x3FFF
        h = struct.unpack("<H", raw)[0] & 0x3FFF
        return int(w), int(h)
    if chunk_type == b"VP8L" and len(raw) >= 25:
        bits = struct.unpack("<I", raw)[0]
        w = (bits & 0x3FFF) + 1
        h = ((bits >> 14) & 0x3FFF) + 1
        return int(w), int(h)
    return 0, 0


def inspect_image_data_url(data_url: str) -> ImageTelemetry:
    """
    Validates a base64 image data URL, checks magic bytes & size limits,
    and extracts resolution without external C dependencies.
    """
    match = _DATA_URL_RE.match((data_url or "").strip())
    if not match:
        raise ValueError("Image must be a valid base64 data URL (image/png, image/jpeg, or image/webp).")

    mime = match.group(1).lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    b64_payload = re.sub(r"\s+", "", match.group(2))

    try:
        raw_bytes = base64.b64decode(b64_payload, validate=True)
    except Exception as exc:
        raise ValueError(f"Corrupt base64 image encoding: {exc}") from exc

    byte_size = len(raw_bytes)
    if byte_size < 32:
        raise ValueError("Image payload is too small to be a valid screenshot.")
    if byte_size > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds maximum allowed size ({MAX_IMAGE_BYTES // (1024 * 1024)} MB).")

    if mime == "image/png":
        width, height = _parse_png_dimensions(raw_bytes)
    elif mime == "image/jpeg":
        width, height = _parse_jpeg_dimensions(raw_bytes)
    else:
        width, height = _parse_webp_dimensions(raw_bytes)

    aspect = f"{round(width / height, 2)}:1" if width > 0 and height > 0 else "unknown"
    return ImageTelemetry(
        mime_type=mime,
        width=width,
        height=height,
        byte_size=byte_size,
        size_kb=round(byte_size / 1024.0, 2),
        aspect_ratio=aspect,
    )


def classify_error_signatures(text: str) -> List[Dict[str, str]]:
    if not text:
        return []
    hits: List[Dict[str, str]] = []
    for code, label, pattern, hint in _ERROR_SIGNATURES:
        if pattern.search(text):
            hits.append({"code": code, "label": label, "hint": hint})
    return hits


def _try_optional_local_ocr(data_url: str) -> str:
    """Uses pytesseract + PIL if installed on the host; silently returns '' otherwise."""
    if importlib.util.find_spec("pytesseract") is None or importlib.util.find_spec("PIL") is None:
        return ""
    try:
        import pytesseract  # type: ignore
        from PIL import Image  # type: ignore

        b64_part = data_url.split(",", 1)[1]
        img = Image.open(io.BytesIO(base64.b64decode(b64_part)))
        return str(pytesseract.image_to_string(img) or "").strip()
    except Exception:
        return ""


class VisionScreenshotDebugger:
    """
    Multimodal Vision & Screenshot Debugger for LUMO AI.
    Uses unified NVIDIA_VISION_MODEL_ID (nvidia/nemotron-3.5-super-vl-120b-a12b)
    or a dedicated self-hosted VLM endpoint with transient 429/502/503/504 retries.
    """

    def __init__(self) -> None:
        self.vision_base_url = (os.getenv("LUMO_VISION_BASE_URL") or "").strip().rstrip("/")
        self.vision_model_override = (os.getenv("LUMO_VISION_MODEL") or "").strip()

    def _is_vision_backend_ready(self) -> bool:
        return bool(self.vision_base_url) or ai_client.is_configured()

    def _resolve_vision_model_name(self, model_slug: str = "lumo-pro-ultra") -> str:
        if self.vision_model_override:
            return self.vision_model_override
        if ai_client._nvidia_enabled():
            return (
                (DEFAULT_NVIDIA_VISION_MODEL_ID if "nemotron-3.5-super-vl" in os.getenv("NVIDIA_VISION_MODEL_ID", "") else (os.getenv("NVIDIA_VISION_MODEL_ID", "").strip() or DEFAULT_NVIDIA_VISION_MODEL_ID))
                or DEFAULT_NVIDIA_VISION_MODEL_ID
            )
        return model_registry.get_model(model_slug).resolve_upstream_model()

    def _resolve_vision_endpoint(self) -> str:
        if self.vision_base_url:
            if self.vision_base_url.endswith("/chat/completions"):
                return self.vision_base_url
            if self.vision_base_url.endswith("/v1"):
                return f"{self.vision_base_url}/chat/completions"
            return f"{self.vision_base_url}/v1/chat/completions"
        backend = ai_client.resolve_backend_type()
        return ai_client._resolve_chat_completions_url(backend)

    def get_readiness(self) -> Dict[str, Any]:
        ready = self._is_vision_backend_ready()
        ocr_ready = (
            importlib.util.find_spec("pytesseract") is not None
            and importlib.util.find_spec("PIL") is not None
        )
        return {
            "ready": ready,
            "vision_backend_configured": ready,
            "dedicated_vision_url": bool(self.vision_base_url),
            "vision_model": self._resolve_vision_model_name() if ready else "unconfigured",
            "local_ocr_installed": ocr_ready,
            "supported_modes": list(VALID_VISION_MODES),
            "detail": (
                None
                if ready
                else "Set NVIDIA_API_KEY, LUMO_VISION_BASE_URL, or LUMO_INFERENCE_BASE_URL to enable Vision Debugging."
            ),
        }

    async def analyze_stream(
        self,
        image_data_url: str,
        prompt: str = "",
        mode: VisionDebugMode = "error_fix",
        code_context: Optional[str] = None,
        model_slug: str = "lumo-pro-ultra",
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        req_id = request_id or f"vis-{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        try:
            telemetry = inspect_image_data_url(image_data_url)
        except ValueError as exc:
            yield {"event": "error", "data": {"code": "INVALID_IMAGE", "error": str(exc)}}
            return

        ocr_text = _try_optional_local_ocr(image_data_url)
        telemetry.ocr_text = ocr_text
        combined_text_for_sig = f"{prompt}\n{ocr_text}\n{code_context or ''}"
        telemetry.detected_signatures = classify_error_signatures(combined_text_for_sig)

        yield {
            "event": "image_inspected",
            "data": telemetry.to_dict(),
        }

        if not self._is_vision_backend_ready():
            yield {
                "event": "error",
                "data": {
                    "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                    "error": (
                        f"MODEL_NOT_CONFIGURED — Inspected {telemetry.mime_type} screenshot "
                        f"({telemetry.width}x{telemetry.height}, {telemetry.size_kb} KB), "
                        "but neither NVIDIA_API_KEY nor LUMO_VISION_BASE_URL is configured."
                    ),
                },
            }
            return

        clean_mode: VisionDebugMode = mode if mode in VALID_VISION_MODES else "error_fix"
        model = model_registry.get_model(model_slug)
        target_model_name = self._resolve_vision_model_name(model_slug)

        mode_directive = {
            "error_fix": (
                "Analyze the error message, stack trace, or broken UI in the screenshot. "
                "Provide: 1) Exact Root Cause, 2) Step-by-Step Diagnosis, and 3) Complete Copy-Paste Code Fix."
            ),
            "ui_to_code": (
                "Reconstruct the UI shown in the screenshot as clean, responsive, production-ready "
                "Next.js/React TSX + Tailwind CSS (or self-contained HTML/CSS) matching colors, spacing, and typography."
            ),
            "ui_audit": (
                "Conduct a senior UI/UX & Accessibility audit of the screenshot covering visual hierarchy, "
                "contrast ratios, alignment bugs, mobile responsiveness, and concrete CSS fixes."
            ),
            "diagram_to_arch": (
                "Translate the architecture or flowchart diagram in the screenshot into a complete technical "
                "specification with database tables, API endpoints, data flow, and failure modes."
            ),
        }[clean_mode]

        system_prompt = (
            f"You are LUMO Vision & Screenshot Debugger ({target_model_name}).\n"
            f"Task Directive: {mode_directive}\n"
            "Rules:\n"
            "1. Read every visible line of text, error code, file path, and UI element in the image carefully.\n"
            "2. Never guess invisible lines—if something is cropped, explicitly state what is visible vs. inferred.\n"
            "3. Deliver complete, runnable copy-paste code fixes.\n"
            "4. Match the user's language (English or Hinglish)."
        )

        user_text_parts = [
            f"Mode: {clean_mode}",
            f"Image Metadata: {telemetry.width}x{telemetry.height} ({telemetry.mime_type})",
        ]
        if prompt.strip():
            user_text_parts.append(f"User Question / Symptom: {prompt.strip()}")
        if ocr_text:
            user_text_parts.append(f"Pre-Extracted OCR Text:\n{ocr_text[:2000]}")
        if telemetry.detected_signatures:
            user_text_parts.append(
                f"Detected Error Signatures: {json.dumps(telemetry.detected_signatures)}"
            )
        if code_context and code_context.strip():
            user_text_parts.append(
                f"Related Source Code Context:\n```\n{code_context.strip()[:8000]}\n```"
            )

        endpoint_url = self._resolve_vision_endpoint()
        http_client = ai_client._get_async_http()
        headers = ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True)
        api_key_secret = ai_client._get_nvidia_api_key()

        payload = {
            "model": target_model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "\n\n".join(user_text_parts)},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                },
            ],
            "temperature": 0.25,
            "max_tokens": min(4096, model.max_output_tokens),
            "stream": True,
        }

        yield {
            "event": "vision_started",
            "data": {"request_id": req_id, "model": target_model_name, "mode": clean_mode},
        }

        last_err = "Vision stream returned no output."
        emitted_any = False

        for attempt in range(3):
            think_filter = ThinkTagStreamFilter()
            try:
                async with http_client.stream(
                    "POST",
                    endpoint_url,
                    json=payload,
                    timeout=STREAM_TIMEOUT,
                    headers=headers,
                ) as resp:
                    if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                        body = (await resp.aread()).decode("utf-8", "ignore")[:240]
                        last_err = redact_secrets(
                            f"Vision HTTP {resp.status_code}: {body}", [api_key_secret]
                        )
                        await asyncio.sleep(1.2 * (attempt + 1))
                        continue

                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", "ignore")[:240]
                        raise InferenceConfigurationError(
                            LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                            redact_secrets(
                                f"Vision inference server returned HTTP {resp.status_code}: {body}",
                                [api_key_secret],
                            ),
                        )

                    async for line in resp.aiter_lines():
                        if ai_client.is_cancelled(req_id):
                            break
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            delta = (
                                ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
                                or ""
                            )
                            if delta:
                                clean_delta = think_filter.feed(str(delta))
                                if clean_delta:
                                    emitted_any = True
                                    yield {
                                        "event": "token",
                                        "data": {"delta": clean_delta, "model": target_model_name},
                                    }
                        except json.JSONDecodeError:
                            continue

                tail = think_filter.flush()
                if tail:
                    emitted_any = True
                    yield {"event": "token", "data": {"delta": tail, "model": target_model_name}}
                break
            except Exception as exc:
                last_err = redact_secrets(str(exc), [api_key_secret])
                if not emitted_any and attempt < 2:
                    await asyncio.sleep(1.2 * (attempt + 1))
                    continue
                yield {
                    "event": "error",
                    "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": last_err},
                }
                return

        if not emitted_any:
            yield {
                "event": "error",
                "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": last_err},
            }
            return

        yield {
            "event": "done",
            "data": {
                "request_id": req_id,
                "mode": clean_mode,
                "model": target_model_name,
                "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }


vision_debugger = VisionScreenshotDebugger()
