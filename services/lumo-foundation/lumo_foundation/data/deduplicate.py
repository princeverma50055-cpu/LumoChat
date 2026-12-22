"""Exact deduplication, MinHash LSH near-deduplication, and eval contamination guard."""

from __future__ import annotations

import hashlib
import re
import struct
from collections import defaultdict

_WS_COLLAPSE_RE = re.compile(r"\s+")
_WORD_TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)


def _normalize_for_exact_hash(text: str) -> str:
    return _WS_COLLAPSE_RE.sub(" ", text.strip().lower())


def _word_shingles(text: str, k: int = 5) -> set[str]:
    tokens = _WORD_TOKEN_RE.findall(text.lower())
    if not tokens:
        return set()
    if len(tokens) < k:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


class ExactDeduplicator:
    """Tracks normalized SHA-256 hashes for exact duplicate elimination."""

    def __init__(self) -> None:
        self._seen_hashes: set[str] = set()
        self.duplicates_dropped: int = 0

    def compute_hash(self, text: str) -> str:
        normalized = _normalize_for_exact_hash(text).encode("utf-8")
        return hashlib.sha256(normalized).hexdigest()

    def is_duplicate_or_add(self, text: str) -> bool:
        digest = self.compute_hash(text)
        if digest in self._seen_hashes:
            self.duplicates_dropped += 1
            return True
        self._seen_hashes.add(digest)
        return False

    @property
    def unique_count(self) -> int:
        return len(self._seen_hashes)


class MinHashNearDeduplicator:
    """Pure-Python MinHash + LSH banding near-duplicate detector.

    Uses 64 deterministic universal hash permutations split into `num_bands` bands
    of `rows_per_band` hashes, followed by exact MinHash Jaccard verification.
    """

    _MERSENNE_PRIME = (1 << 61) - 1

    def __init__(
        self,
        num_perm: int = 64,
        num_bands: int = 16,
        shingle_size: int = 5,
        jaccard_threshold: float = 0.80,
    ) -> None:
        if num_perm % num_bands != 0:
            raise ValueError(f"num_perm ({num_perm}) must be divisible by num_bands ({num_bands}).")
        if not (0.0 < jaccard_threshold <= 1.0):
            raise ValueError(f"jaccard_threshold must be in (0, 1], got {jaccard_threshold}.")

        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands
        self.shingle_size = shingle_size
        self.jaccard_threshold = jaccard_threshold

        # Deterministic permutation coefficients (a_i, b_i) derived from SHA-256
        self._coeffs: list[tuple[int, int]] = []
        for i in range(num_perm):
            seed_bytes = hashlib.sha256(f"lumo-minhash-{i}".encode("utf-8")).digest()
            a, b = struct.unpack("<QQ", seed_bytes[:16])
            a = (a % (self._MERSENNE_PRIME - 1)) + 1
            b = b % self._MERSENNE_PRIME
            self._coeffs.append((a, b))

        self._buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(num_bands)]
        self._signatures: list[tuple[int, ...]] = []
        self.near_duplicates_dropped: int = 0

    def _signature(self, text: str) -> tuple[int, ...] | None:
        shingles = _word_shingles(text, k=self.shingle_size)
        if not shingles:
            return None

        shingle_hashes = [
            struct.unpack("<Q", hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest())[0]
            % self._MERSENNE_PRIME
            for s in shingles
        ]
        prime = self._MERSENNE_PRIME
        sig: list[int] = []
        for a, b in self._coeffs:
            min_val = min((a * h + b) % prime for h in shingle_hashes)
            sig.append(min_val)
        return tuple(sig)

    @staticmethod
    def _estimate_jaccard(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
        matches = sum(1 for x, y in zip(sig_a, sig_b, strict=True) if x == y)
        return matches / len(sig_a)

    def _band_keys(self, sig: tuple[int, ...]) -> list[bytes]:
        r = self.rows_per_band
        keys: list[bytes] = []
        for b in range(self.num_bands):
            band_slice = sig[b * r : (b + 1) * r]
            keys.append(struct.pack(f"<{r}Q", *band_slice))
        return keys

    def is_near_duplicate_or_add(self, text: str) -> bool:
        sig = self._signature(text)
        if sig is None:
            return False

        band_keys = self._band_keys(sig)
        candidate_indices: set[int] = set()
        for b_idx, key in enumerate(band_keys):
            hits = self._buckets[b_idx].get(key)
            if hits:
                candidate_indices.update(hits)

        for cand_idx in candidate_indices:
            if self._estimate_jaccard(sig, self._signatures[cand_idx]) >= self.jaccard_threshold:
                self.near_duplicates_dropped += 1
                return True

        new_idx = len(self._signatures)
        self._signatures.append(sig)
        for b_idx, key in enumerate(band_keys):
            self._buckets[b_idx][key].append(new_idx)
        return False


class ContaminationGuard:
    """Blocks training documents that match held-out evaluation/test documents.

    Checks both exact normalized hashes and overlapping word n-grams (default 10-grams).
    """

    def __init__(self, ngram_size: int = 10) -> None:
        if ngram_size < 4:
            raise ValueError(f"ngram_size must be >= 4, got {ngram_size}.")
        self.ngram_size = ngram_size
        self._eval_exact_hashes: set[str] = set()
        self._eval_ngrams: set[str] = set()
        self.eval_documents_indexed: int = 0
        self.contaminated_blocked: int = 0

    def register_eval_document(self, text: str) -> None:
        norm = _normalize_for_exact_hash(text)
        if not norm:
            return
        self._eval_exact_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        for ng in _word_shingles(text, k=self.ngram_size):
            self._eval_ngrams.add(hashlib.blake2b(ng.encode("utf-8"), digest_size=12).hexdigest())
        self.eval_documents_indexed += 1

    def is_contaminated(self, text: str) -> bool:
        if self.eval_documents_indexed == 0:
            return False
        norm = _normalize_for_exact_hash(text)
        exact_digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if exact_digest in self._eval_exact_hashes:
            self.contaminated_blocked += 1
            return True
        for ng in _word_shingles(text, k=self.ngram_size):
            if hashlib.blake2b(ng.encode("utf-8"), digest_size=12).hexdigest() in self._eval_ngrams:
                self.contaminated_blocked += 1
                return True
        return False
