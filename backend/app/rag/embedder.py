"""
LUMO Self-Hosted Embedding Client (Part 12 — Memory & Knowledge Isolation)
- Zero fake SHA-512 fallback vectors.
- Strictly blocks external third-party AI embedding providers.
- Fails honestly with EMBEDDING_NOT_CONFIGURED when no self-hosted embedding server is configured.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx

from app.ai.registry import FORBIDDEN_EXTERNAL_HOSTS

logger = logging.getLogger("lumo.rag.embedder")

DEFAULT_EMBEDDING_MODEL = os.getenv("LUMO_EMBEDDING_MODEL", "").strip()
DEFAULT_EMBEDDING_DIM = int(os.getenv("LUMO_EMBEDDING_DIM", "1024"))


class EmbeddingNotConfiguredError(RuntimeError):
    """Raised when no self-hosted embedding service is configured, permitted, or reachable."""


@dataclass
class EmbeddingBatchResult:
    model: str
    dimension: int
    vectors: List[List[float]]


def _is_permitted_self_hosted_embedding_url(url: str) -> bool:
    if not url:
        return False
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme.lower() not in {"http", "https"}:
            return False
        host = (parsed.hostname or "").lower()
    except Exception:
        return False
    if not host:
        return False
    for forbidden in FORBIDDEN_EXTERNAL_HOSTS:
        if host == forbidden or host.endswith(f".{forbidden}"):
            return False
    return True


class LocalEmbeddingGenerator:
    """Self-hosted embedding adapter strictly separate from LUMO Pro foundation weights."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        dimension: Optional[int] = None,
        timeout: float = 15.0,
    ) -> None:
        self.model_name = (
            model_name if model_name is not None else os.getenv("LUMO_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        ).strip()
        raw_url = base_url if base_url is not None else os.getenv("LUMO_EMBEDDING_URL", "")
        self.base_url = raw_url.strip().rstrip("/")
        self.dimension = dimension or int(os.getenv("LUMO_EMBEDDING_DIM", str(DEFAULT_EMBEDDING_DIM)))
        self.timeout = timeout

    def is_configured(self) -> bool:
        return bool(self.base_url) and _is_permitted_self_hosted_embedding_url(self.base_url)

    def get_status(self) -> Dict[str, Any]:
        """Report honest self-hosted embedding readiness (Part 12)."""
        if not self.base_url:
            return {
                "configured": False,
                "status_code": "EMBEDDING_NOT_CONFIGURED",
                "model": self.model_name or None,
                "dimension": self.dimension,
                "detail": (
                    "No self-hosted embedding model/service is configured. "
                    "Set LUMO_EMBEDDING_URL to a self-hosted embedding server to enable vector retrieval."
                ),
            }
        if not _is_permitted_self_hosted_embedding_url(self.base_url):
            return {
                "configured": False,
                "status_code": "EXTERNAL_EMBEDDING_PROVIDER_BLOCKED",
                "model": self.model_name or None,
                "dimension": self.dimension,
                "detail": "External third-party embedding APIs are blocked by LUMO privacy policy.",
            }
        return {
            "configured": True,
            "status_code": "SELF_HOSTED_EMBEDDING_CONFIGURED",
            "model": self.model_name or "self-hosted-default",
            "dimension": self.dimension,
            "detail": "Self-hosted embedding endpoint configured.",
        }

    def _resolve_endpoint(self) -> str:
        if self.base_url.endswith("/embeddings"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/embeddings"
        return f"{self.base_url}/v1/embeddings"

    async def embed_batch(self, texts: List[str]) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(
                model=self.model_name or "unconfigured",
                dimension=self.dimension,
                vectors=[],
            )

        if not self.base_url:
            raise EmbeddingNotConfiguredError(
                "EMBEDDING_NOT_CONFIGURED — Set LUMO_EMBEDDING_URL to a self-hosted embedding service."
            )

        if not _is_permitted_self_hosted_embedding_url(self.base_url):
            raise EmbeddingNotConfiguredError(
                "EXTERNAL_EMBEDDING_PROVIDER_BLOCKED — External AI embedding APIs are forbidden. "
                "Use a self-hosted embedding server only."
            )

        endpoint = self._resolve_endpoint()
        payload_body: Dict[str, Any] = {"input": texts}
        if self.model_name:
            payload_body["model"] = self.model_name

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(endpoint, json=payload_body)
        except Exception as exc:
            raise EmbeddingNotConfiguredError(
                f"EMBEDDING_SERVICE_UNAVAILABLE — Could not reach self-hosted endpoint {endpoint}: {exc}"
            ) from exc

        if response.status_code != 200:
            raise EmbeddingNotConfiguredError(
                f"EMBEDDING_SERVICE_ERROR — Self-hosted embedding server returned HTTP {response.status_code}."
            )

        payload = response.json()
        raw_items = payload.get("data") or []
        if len(raw_items) != len(texts):
            raise EmbeddingNotConfiguredError(
                f"EMBEDDING_SERVICE_ERROR — Expected {len(texts)} vectors, got {len(raw_items)}."
            )

        vectors: List[List[float]] = []
        actual_dim = 0
        for item in raw_items:
            vec = [float(x) for x in item["embedding"]]
            if actual_dim == 0:
                actual_dim = len(vec)
            vectors.append(self._l2_normalize(vec))

        return EmbeddingBatchResult(
            model=str(payload.get("model") or self.model_name or "self-hosted"),
            dimension=actual_dim or self.dimension,
            vectors=vectors,
        )

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        result = await self.embed_batch(texts)
        return result.vectors

    async def embed_query(self, query: str) -> List[float]:
        vectors = await self.embed_texts([query])
        return vectors[0]

    @staticmethod
    def _l2_normalize(vector: List[float]) -> List[float]:
        norm = math.sqrt(sum(x * x for x in vector))
        if norm < 1e-12:
            return vector
        return [round(x / norm, 6) for x in vector]


embedding_generator = LocalEmbeddingGenerator()
