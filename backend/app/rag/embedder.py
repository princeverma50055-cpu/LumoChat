"""
LUMO Self-Hosted Embedding Client (Phase 3 — P1-8)
- Removes fake SHA-512 deterministic fallback vectors.
- Fails loudly with EMBEDDING_NOT_CONFIGURED when unconfigured or unreachable.
- Defaults to multilingual `BAAI/bge-m3` (1024-d) via dedicated TEI / OpenAI-compatible server.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from typing import List, Optional

import httpx

logger = logging.getLogger("lumo.rag.embedder")

DEFAULT_EMBEDDING_MODEL = os.getenv("LUMO_EMBEDDING_MODEL", "BAAI/bge-m3")
DEFAULT_EMBEDDING_DIM = int(os.getenv("LUMO_EMBEDDING_DIM", "1024"))


class EmbeddingNotConfiguredError(RuntimeError):
    """Raised when no self-hosted embedding service is configured or reachable."""


@dataclass
class EmbeddingBatchResult:
    model: str
    dimension: int
    vectors: List[List[float]]


class LocalEmbeddingGenerator:
    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        dimension: Optional[int] = None,
        timeout: float = 15.0,
    ) -> None:
        self.model_name = (model_name or os.getenv("LUMO_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()
        raw_url = base_url if base_url is not None else os.getenv("LUMO_EMBEDDING_URL", "")
        self.base_url = raw_url.strip().rstrip("/")
        self.dimension = dimension or int(os.getenv("LUMO_EMBEDDING_DIM", str(DEFAULT_EMBEDDING_DIM)))
        self.timeout = timeout

    def is_configured(self) -> bool:
        return bool(self.base_url)

    def _resolve_endpoint(self) -> str:
        if self.base_url.endswith("/embeddings"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/embeddings"
        return f"{self.base_url}/v1/embeddings"

    async def embed_batch(self, texts: List[str]) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(model=self.model_name, dimension=self.dimension, vectors=[])

        if not self.is_configured():
            raise EmbeddingNotConfiguredError(
                "EMBEDDING_NOT_CONFIGURED — Set LUMO_EMBEDDING_URL to a self-hosted embedding service (e.g. text-embeddings-inference)."
            )

        endpoint = self._resolve_endpoint()
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    endpoint,
                    json={"model": self.model_name, "input": texts},
                )
        except Exception as exc:
            raise EmbeddingNotConfiguredError(
                f"EMBEDDING_SERVICE_UNAVAILABLE — Could not reach {endpoint}: {exc}"
            ) from exc

        if response.status_code != 200:
            raise EmbeddingNotConfiguredError(
                f"EMBEDDING_SERVICE_ERROR — Embedding server returned HTTP {response.status_code}."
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
            model=str(payload.get("model") or self.model_name),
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
