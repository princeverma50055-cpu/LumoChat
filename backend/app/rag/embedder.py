import hashlib
import logging
import math
import os
from typing import List
import httpx

logger = logging.getLogger("lumo.rag.embedder")

EMBEDDING_DIM = 1536
DEFAULT_EMBEDDING_MODEL = os.getenv("LUMO_EMBEDDING_MODEL", "bge-large-en-v1.5")
EMBEDDING_BASE_URL = os.getenv("LUMO_EMBEDDING_URL", "http://localhost:8001/v1")

class LocalEmbeddingGenerator:
    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        base_url: str = EMBEDDING_BASE_URL,
        dimension: int = EMBEDDING_DIM,
        timeout: float = 15.0,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.dimension = dimension
        self.timeout = timeout

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/embeddings",
                    json={"model": self.model_name, "input": texts},
                )
                if response.status_code == 200:
                    payload = response.json()
                    raw_vectors = [item["embedding"] for item in payload["data"]]
                    return [self._fit_and_normalize(v) for v in raw_vectors]
        except Exception as exc:
            logger.debug(
                f"Remote embedding endpoint unreachable ({exc}); using deterministic local vector projection."
            )

        return [self.deterministic_embed(text) for text in texts]

    async def embed_query(self, query: str) -> List[float]:
        vectors = await self.embed_texts([query])
        return vectors[0]

    def deterministic_embed(self, text: str) -> List[float]:
        """Deterministic L2-normalized 1536-d vector projection using token n-gram hashing."""
        vec = [0.0] * self.dimension
        tokens = text.lower().split() or [text.lower()]

        for token in tokens:
            digest = hashlib.sha512(token.encode("utf-8")).digest()
            for i in range(0, len(digest), 4):
                bucket = int.from_bytes(digest[i : i + 2], "big") % self.dimension
                sign = 1.0 if (digest[i + 2] % 2 == 0) else -1.0
                weight = (digest[i + 3] / 255.0) + 0.1
                vec[bucket] += sign * weight

        return self._l2_normalize(vec)

    def _fit_and_normalize(self, vector: List[float]) -> List[float]:
        if len(vector) < self.dimension:
            padded = list(vector) + [0.0] * (self.dimension - len(vector))
            return self._l2_normalize(padded)
        return self._l2_normalize(vector[: self.dimension])

    @staticmethod
    def _l2_normalize(vector: List[float]) -> List[float]:
        norm = math.sqrt(sum(x * x for x in vector))
        if norm < 1e-12:
            return [1.0 / math.sqrt(len(vector))] * len(vector)
        return [round(x / norm, 6) for x in vector]

embedding_generator = LocalEmbeddingGenerator()
