from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import httpx

logger = logging.getLogger("lumo.ai.image_generator")

NVIDIA_GENAI_BASE = "https://ai.api.nvidia.com/v1/genai"

DEFAULT_T2I_MODELS = [
    "black-forest-labs/flux-3-image-klein",
    "black-forest-labs/flux.1-dev",
    "black-forest-labs/flux.1-schnell",
    "stabilityai/stable-diffusion-3.5-large",
]

DEFAULT_EDIT_MODELS = [
    "black-forest-labs/flux-3-image-klein",
    "black-forest-labs/flux.1-kontext-dev",
    "black-forest-labs/flux.1-dev",
]

ASPECT_DIMENSIONS: Dict[str, Tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "4:3": (1152, 896),
    "3:4": (896, 1152),
    "3:2": (1216, 832),
    "2:3": (832, 1216),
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
    return "image/png", "png"


def _sanitize_slug(prompt: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (prompt or "lumo_image").strip()).strip("_")[:42] or "lumo_image"
    return f"{slug}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"


def _extract_b64_from_response(data: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    artifacts = data.get("artifacts")
    if isinstance(artifacts, list) and artifacts:
        first = artifacts[0]
        if isinstance(first, dict):
            if str(first.get("finishReason") or "").upper() == "CONTENT_FILTERED":
                return None, "CONTENT_FILTERED"
            b64 = first.get("base64") or first.get("b64_json")
            if isinstance(b64, str) and len(b64.strip()) > 64:
                return b64.strip(), None

    if isinstance(data.get("image"), str) and len(data["image"].strip()) > 64:
        raw_img = data["image"].strip()
        if "," in raw_img and raw_img.startswith("data:"):
            raw_img = raw_img.split(",", 1)[1]
        return raw_img, None

    items = data.get("data")
    if isinstance(items, list) and items and isinstance(items[0], dict):
        b64 = items[0].get("b64_json") or items[0].get("base64")
        if isinstance(b64, str) and len(b64.strip()) > 64:
            return b64.strip(), None

    return None, None


@dataclass
class StoredImageRecord:
    image_id: str
    filename: str
    mime_type: str
    raw_bytes: bytes
    created_at: float


class NvidiaFluxImageGenerator:
    """
    Production LUMO Image Studio powered by NVIDIA NIM FLUX models using the
    existing NVIDIA_API_KEY (zero Google/third-party billing required).
    """

    def __init__(self, max_cached: int = 50, ttl_seconds: int = 7200) -> None:
        self._store: OrderedDict[str, StoredImageRecord] = OrderedDict()
        self._max_cached = max_cached
        self._ttl_seconds = ttl_seconds

    @staticmethod
    def _get_api_key() -> str:
        return (
            os.getenv("NVIDIA_API_KEY", "").strip()
            or os.getenv("NVIDIA_NIM_API_KEY", "").strip()
            or os.getenv("LUMO_INFERENCE_API_KEY", "").strip()
        )

    @staticmethod
    def _t2i_candidates() -> List[str]:
        env_m = os.getenv("NVIDIA_IMAGE_MODEL", "").strip()
        ordered = ([env_m] if env_m else []) + DEFAULT_T2I_MODELS
        seen: set[str] = set()
        return [m for m in ordered if m and not (m in seen or seen.add(m))]

    @staticmethod
    def _edit_candidates() -> List[str]:
        env_m = os.getenv("NVIDIA_IMAGE_EDIT_MODEL", "").strip()
        ordered = ([env_m] if env_m else []) + DEFAULT_EDIT_MODELS
        seen: set[str] = set()
        return [m for m in ordered if m and not (m in seen or seen.add(m))]

    def is_configured(self) -> bool:
        return bool(self._get_api_key())

    def get_readiness(self) -> Dict[str, Any]:
        configured = self.is_configured()
        cands = self._t2i_candidates()
        return {
            "ready": configured,
            "engine": "lumo-image-studio",
            "primary_model": cands[0],
            "fallback_models": cands[1:],
            "edit_models": self._edit_candidates(),
            "supported_aspect_ratios": sorted(ASPECT_DIMENSIONS.keys()),
            "cached_images": len(self._store),
            "detail": None if configured else "Set NVIDIA_API_KEY on backend to enable Image Studio.",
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

    async def _enhance_visual_prompt(self, raw_prompt: str, is_edit: bool) -> str:
        """Converts Hinglish/Hindi or brief prompts into vivid English visual prompts for FLUX."""
        needs_enhance = (
            len(raw_prompt) < 75
            or bool(re.search(r"[^\x00-\x7F]", raw_prompt))
            or bool(re.search(r"\b(banao|bana|dikhao|chahiye|mujhe|ek|ka|ki|ke|mein|tasveer|karo|dedo)\b", raw_prompt, re.I))
        )
        if not needs_enhance:
            return raw_prompt

        try:
            from app.ai.client import ai_client
            from app.ai.registry import model_registry

            if not ai_client.is_configured():
                return raw_prompt

            sys_inst = (
                "Rewrite the user's request into a single concise, vivid English image-editing instruction (max 55 words). Output ONLY the prompt."
                if is_edit
                else "Rewrite the user's request into a single rich, photorealistic or artistic English text-to-image prompt (max 65 words) with lighting, composition, and style details. Output ONLY the final prompt."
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
                return enhanced
        except Exception as exc:
            logger.debug("Prompt enhancement skipped: %s", exc)
        return raw_prompt

    @staticmethod
    def _build_payload_variants(
        model_id: str,
        prompt: str,
        ratio: str,
        width: int,
        height: int,
        seed: int,
        ref_image: Optional[str],
    ) -> List[Dict[str, Any]]:
        if model_id == "black-forest-labs/flux-3-image-klein":
            base: Dict[str, Any] = {"prompt": prompt, "width": width, "height": height, "steps": 16, "seed": seed}
            if ref_image:
                base["image"] = [ref_image]
            variants = [base]
            if (width, height) != (1024, 1024):
                sq = dict(base, width=1024, height=1024)
                variants.append(sq)
            return variants

        if model_id == "black-forest-labs/flux.1-kontext-dev":
            base = {"prompt": prompt, "steps": 28, "seed": seed, "cfg_scale": 3.5}
            if ref_image:
                base["image"] = ref_image
            return [base, {"prompt": prompt, "image": ref_image, "steps": 28} if ref_image else {"prompt": prompt, "steps": 28}]

        if model_id == "black-forest-labs/flux.1-dev":
            base = {"prompt": prompt, "mode": "base", "cfg_scale": 3.5, "width": width, "height": height, "seed": seed, "steps": 30}
            variants = [base]
            if (width, height) != (1024, 1024):
                variants.append(dict(base, width=1024, height=1024))
            return variants

        if model_id == "black-forest-labs/flux.1-schnell":
            base = {"prompt": prompt, "width": width, "height": height, "seed": seed, "steps": 4}
            variants = [base]
            if (width, height) != (1024, 1024):
                variants.append(dict(base, width=1024, height=1024))
            return variants

        if "stable-diffusion" in model_id:
            return [
                {"prompt": prompt, "cfg_scale": 5.0, "aspect_ratio": ratio, "seed": seed, "steps": 30},
                {"prompt": prompt, "cfg_scale": 5.0, "aspect_ratio": "1:1", "seed": seed, "steps": 28},
            ]

        return [{"prompt": prompt, "width": 1024, "height": 1024, "seed": seed, "steps": 28}]

    async def generate_image(
        self,
        prompt: str,
        aspect_ratio: Optional[str] = None,
        reference_image_data_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        api_key = self._get_api_key()
        if not api_key:
            raise RuntimeError(
                "IMAGE_NOT_CONFIGURED — NVIDIA_API_KEY is missing on backend."
            )

        clean_prompt = (prompt or "").strip()
        if len(clean_prompt) < 2:
            raise ValueError("Image prompt must be at least 2 characters.")

        has_ref = bool(reference_image_data_url and reference_image_data_url.startswith("data:image/"))
        ratio = detect_aspect_ratio(clean_prompt, aspect_ratio)
        width, height = ASPECT_DIMENSIONS[ratio]
        seed = random.randint(1, 2_147_483_000)

        t0 = time.perf_counter()
        visual_prompt = await self._enhance_visual_prompt(clean_prompt, is_edit=has_ref)
        candidates = self._edit_candidates() if has_ref else self._t2i_candidates()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

        last_error = "Image engine did not return image bytes."

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=55.0, write=30.0, pool=15.0)
        ) as client:
            for model_id in candidates:
                url = f"{NVIDIA_GENAI_BASE}/{model_id}"
                use_ref = reference_image_data_url if (has_ref and model_id != "black-forest-labs/flux.1-dev") else None
                variants = self._build_payload_variants(
                    model_id=model_id,
                    prompt=visual_prompt,
                    ratio=ratio,
                    width=width,
                    height=height,
                    seed=seed,
                    ref_image=use_ref,
                )

                for v_idx, payload in enumerate(variants):
                    try:
                        resp = await client.post(url, headers=headers, json=payload)
                        if resp.status_code in (400, 422) and v_idx + 1 < len(variants):
                            continue
                        if resp.status_code >= 400:
                            err_txt = _redact_key(resp.text[:220], api_key)
                            logger.warning("Image candidate %s HTTP %s: %s", model_id, resp.status_code, err_txt)
                            last_error = f"HTTP {resp.status_code}"
                            break

                        data = resp.json()
                        img_b64, filter_reason = _extract_b64_from_response(data)
                        if filter_reason == "CONTENT_FILTERED":
                            last_error = "Prompt triggered safety filter on one engine"
                            break
                        if not img_b64:
                            last_error = "Empty image response"
                            break

                        raw_bytes = base64.b64decode(img_b64)
                        if len(raw_bytes) < 2048:
                            last_error = "Generated image payload too small"
                            break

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

                        return {
                            "image_id": image_id,
                            "filename": filename,
                            "mime_type": mime_type,
                            "aspect_ratio": ratio,
                            "size_kb": round(len(raw_bytes) / 1024.0, 1),
                            "download_url": f"/api/lumo/images?id={image_id}",
                            "data_url": f"data:{mime_type};base64,{img_b64}",
                            "caption": f"Generated HD image ({ratio})",
                            "enhanced_prompt": visual_prompt[:300],
                            "prompt": clean_prompt[:300],
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        }
                    except Exception as exc:
                        last_error = _redact_key(str(exc), api_key)
                        logger.warning("Image candidate %s error: %s", model_id, last_error)
                        break

        raise RuntimeError(f"LUMO Image Studio is temporarily busy ({last_error[:120]}). Please tap Retry.")


lumo_image_generator = NvidiaFluxImageGenerator()
nano_banana_generator = lumo_image_generator
