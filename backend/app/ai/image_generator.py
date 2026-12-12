from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import httpx

logger = logging.getLogger("lumo.ai.image_generator")

CLOUDFLARE_AI_BASE = "https://api.cloudflare.com/client/v4/accounts"

DEFAULT_CF_IMAGE_MODELS = [
    "@cf/black-forest-labs/flux-1-schnell",
    "@cf/bytedance/stable-diffusion-xl-lightning",
    "@cf/stabilityai/stable-diffusion-xl-base-1.0",
]

ASPECT_DIMENSIONS: Dict[str, Tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1024, 576),
    "9:16": (576, 1024),
    "4:3": (1024, 768),
    "3:4": (768, 1024),
    "3:2": (1024, 680),
    "2:3": (680, 1024),
}


def _redact_key(msg: str, secret: str) -> str:
    return msg.replace(secret, "[REDACTED]") if secret else msg


def detect_aspect_ratio(prompt: str, explicit: Optional[str] = None) -> str:
    if explicit and explicit.strip() in ASPECT_DIMENSIONS:
        return explicit.strip()
    q = (prompt or "").lower()
    if re.search(r"\b(9:16|reel|shorts|story|vertical|portrait|mobile\s+wallpaper|phone\s+wallpaper)\b", q):
        return "9:16"
    if re.search(r"\b(16:9|thumbnail|youtube|banner|landscape|widescreen|desktop\s+wallpaper|cover)\b", q):
        return "16:9"
    if re.search(r"\b(4:3)\b", q):
        return "4:3"
    if re.search(r"\b(3:4|poster)\b", q):
        return "3:4"
    if re.search(r"\b(3:2)\b", q):
        return "3:2"
    if re.search(r"\b(2:3)\b", q):
        return "2:3"
    return "1:1"


def _detect_image_mime(raw: bytes) -> Tuple[str, str]:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", "png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", "jpg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp", "webp"
    return "image/jpeg", "jpg"


def _sanitize_slug(prompt: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (prompt or "lumo_image").strip()).strip("_")[:42] or "lumo_image"
    return f"{slug}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"


@dataclass
class StoredImageRecord:
    image_id: str
    filename: str
    mime_type: str
    raw_bytes: bytes
    created_at: float


class CloudflareFluxImageGenerator:
    """
    Production LUMO Image Studio powered by Cloudflare Workers AI (FLUX.1-schnell).
    100% zero-billing free tier (10,000 Neurons/day) with automatic SDXL fallback.
    """

    def __init__(self, max_cached: int = 50, ttl_seconds: int = 7200) -> None:
        self._store: OrderedDict[str, StoredImageRecord] = OrderedDict()
        self._max_cached = max_cached
        self._ttl_seconds = ttl_seconds

    @staticmethod
    def _get_account_id() -> str:
        return (
            os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
            or os.getenv("CF_ACCOUNT_ID", "").strip()
        )

    @staticmethod
    def _get_api_token() -> str:
        return (
            os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
            or os.getenv("CF_API_TOKEN", "").strip()
        )

    @staticmethod
    def _model_candidates() -> List[str]:
        env_m = os.getenv("CLOUDFLARE_IMAGE_MODEL", "").strip()
        ordered = ([env_m] if env_m else []) + DEFAULT_CF_IMAGE_MODELS
        seen: set[str] = set()
        return [m for m in ordered if m and not (m in seen or seen.add(m))]

    def is_configured(self) -> bool:
        return bool(self._get_account_id() and self._get_api_token())

    def get_readiness(self) -> Dict[str, Any]:
        configured = self.is_configured()
        cands = self._model_candidates()
        missing = []
        if not self._get_account_id():
            missing.append("CLOUDFLARE_ACCOUNT_ID")
        if not self._get_api_token():
            missing.append("CLOUDFLARE_API_TOKEN")
        return {
            "ready": configured,
            "engine": "lumo-image-studio",
            "provider": "cloudflare_workers_ai",
            "primary_model": cands[0],
            "fallback_models": cands[1:],
            "supported_aspect_ratios": sorted(ASPECT_DIMENSIONS.keys()),
            "cached_images": len(self._store),
            "detail": None if configured else f"Add {', '.join(missing)} in Render Environment Variables.",
        }

    def _evict_expired(self) -> None:
        now = time.time()
        for k in [k for k, v in self._store.items() if (now - v.created_at) > self._ttl_seconds]:
            self._store.pop(k, None)
        while len(self._store) > self._max_cached:
            self._store.popitem(last=False)

    def get_image(self, image_id: str) -> Optional[StoredImageRecord]:
        self._evict_expired()
        return self._store.get(image_id)

    async def _enhance_visual_prompt(self, raw_prompt: str, ratio: str) -> str:
        needs_enhance = (
            len(raw_prompt) < 75
            or bool(re.search(r"[^\x00-\x7F]", raw_prompt))
            or bool(re.search(r"\b(banao|bana|dikhao|chahiye|mujhe|ek|ka|ki|ke|mein|tasveer|karo|dedo)\b", raw_prompt, re.I))
        )
        framing = (
            "vertical 9:16 portrait framing" if ratio == "9:16"
            else "wide 16:9 cinematic landscape framing" if ratio == "16:9"
            else ""
        )
        if not needs_enhance:
            return f"{raw_prompt}, {framing}".strip(", ") if framing else raw_prompt

        try:
            from app.ai.client import ai_client
            from app.ai.registry import model_registry

            if not ai_client.is_configured():
                return raw_prompt

            sys_inst = (
                "Rewrite the user's request into one vivid, detailed English text-to-image prompt "
                "(max 65 words) with lighting, camera angle, and style details. Output ONLY the prompt."
            )
            model = model_registry.get_model("lumo-lite")
            chunks: List[str] = []

            async def _collect() -> str:
                async for evt in ai_client.stream_chat_events(
                    model_config=model,
                    messages=[
                        {"role": "system", "content": sys_inst},
                        {"role": "user", "content": raw_prompt},
                    ],
                    temperature=0.35,
                    max_tokens=140,
                    enable_thinking=False,
                ):
                    if evt.get("type") == "content" and evt.get("delta"):
                        chunks.append(str(evt["delta"]))
                return "".join(chunks).strip()

            enhanced = await asyncio.wait_for(_collect(), timeout=6.5)
            enhanced = re.sub(r'^["\']+|["\']+$', "", enhanced).strip()
            if 10 <= len(enhanced) <= 600:
                return f"{enhanced}, {framing}".strip(", ") if framing else enhanced
        except Exception as exc:
            logger.debug("Prompt enhancement skipped: %s", exc)
        return raw_prompt

    @staticmethod
    def _build_payload(model_id: str, prompt: str, width: int, height: int) -> Dict[str, Any]:
        if "flux-1-schnell" in model_id:
            return {"prompt": prompt, "steps": 6}
        if "sdxl-lightning" in model_id or "stable-diffusion-xl-lightning" in model_id:
            return {"prompt": prompt, "width": width, "height": height, "num_steps": 4}
        return {"prompt": prompt, "width": width, "height": height, "num_steps": 18}

    @staticmethod
    def _extract_image_bytes(resp: httpx.Response) -> Tuple[Optional[bytes], Optional[str]]:
        ct = (resp.headers.get("content-type") or "").lower()
        if ct.startswith("image/"):
            return (resp.content if len(resp.content) > 2048 else None), None

        try:
            data = resp.json()
        except Exception:
            return None, "Non-JSON response from image engine"

        if isinstance(data, dict):
            if data.get("success") is False:
                errs = data.get("errors") or []
                msg = str(errs[0].get("message") if errs and isinstance(errs[0], dict) else errs)[:160]
                return None, msg or "Cloudflare Workers AI returned success=false"

            result = data.get("result")
            if isinstance(result, dict) and isinstance(result.get("image"), str):
                b64 = result["image"].strip()
                if b64.startswith("data:") and "," in b64:
                    b64 = b64.split(",", 1)[1]
                raw = base64.b64decode(b64)
                return (raw if len(raw) > 2048 else None), None

        return None, "Image data missing in response"

    async def generate_image(
        self,
        prompt: str,
        aspect_ratio: Optional[str] = None,
        reference_image_data_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        account_id = self._get_account_id()
        api_token = self._get_api_token()
        if not account_id or not api_token:
            raise RuntimeError(
                "IMAGE_NOT_CONFIGURED — Add CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in Render Environment Variables."
            )

        clean_prompt = (prompt or "").strip()
        if len(clean_prompt) < 2:
            raise ValueError("Image prompt must be at least 2 characters.")

        ratio = detect_aspect_ratio(clean_prompt, aspect_ratio)
        width, height = ASPECT_DIMENSIONS[ratio]
        t0 = time.perf_counter()
        visual_prompt = await self._enhance_visual_prompt(clean_prompt, ratio)

        headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        }
        last_error = "Image engine returned empty output."

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=55.0, write=30.0, pool=15.0)
        ) as client:
            for model_id in self._model_candidates():
                url = f"{CLOUDFLARE_AI_BASE}/{account_id}/ai/run/{model_id}"
                payload = self._build_payload(model_id, visual_prompt, width, height)
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code >= 400:
                        err_txt = _redact_key(resp.text[:220], api_token)
                        logger.warning("Cloudflare AI %s HTTP %s: %s", model_id, resp.status_code, err_txt)
                        last_error = f"HTTP {resp.status_code}"
                        continue

                    raw_bytes, parse_err = self._extract_image_bytes(resp)
                    if not raw_bytes:
                        last_error = parse_err or "Empty image bytes"
                        logger.warning("Cloudflare AI %s parse issue: %s", model_id, last_error)
                        continue

                    mime_type, ext = _detect_image_mime(raw_bytes)
                    filename = f"{_sanitize_slug(clean_prompt)}.{ext}"
                    image_id = f"lumo-img-{uuid.uuid4().hex[:12]}"

                    self._evict_expired()
                    self._store[image_id] = StoredImageRecord(
                        image_id=image_id,
                        filename=filename,
                        mime_type=mime_type,
                        raw_bytes=raw_bytes,
                        created_at=time.time(),
                    )

                    b64_out = base64.b64encode(raw_bytes).decode("ascii")
                    return {
                        "image_id": image_id,
                        "filename": filename,
                        "mime_type": mime_type,
                        "aspect_ratio": ratio,
                        "size_kb": round(len(raw_bytes) / 1024.0, 1),
                        "download_url": f"/api/lumo/images?id={image_id}",
                        "data_url": f"data:{mime_type};base64,{b64_out}",
                        "caption": f"Generated HD image ({ratio})",
                        "enhanced_prompt": visual_prompt[:300],
                        "prompt": clean_prompt[:300],
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                except Exception as exc:
                    last_error = _redact_key(str(exc), api_token)
                    logger.warning("Cloudflare AI %s error: %s", model_id, last_error)

        raise RuntimeError(f"LUMO Image Studio is temporarily busy ({last_error[:120]}). Please tap Retry.")


lumo_image_generator = CloudflareFluxImageGenerator()
nano_banana_generator = lumo_image_generator
