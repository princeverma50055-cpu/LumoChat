from __future__ import annotations

import hashlib
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple


@dataclass
class DeduplicationReport:
    input_documents: int
    retained_documents: int
    exact_duplicates_removed: int
    near_duplicates_removed: int
    boilerplate_lines_removed: int
    deduplication_ratio: float
    duplicate_clusters: List[Tuple[str, str, float]] = field(default_factory=list)


class MinHashLSHDeduplicator:
    """
    Production MinHash + Locality Sensitive Hashing (LSH) and Exact SHA-256
    deduplication engine for LUMO pretraining and SFT datasets.
    """

    MERSENNE_PRIME = (1 << 61) - 1
    MAX_HASH = (1 << 32) - 1

    def __init__(
        self,
        num_perm: int = 64,
        num_bands: int = 16,
        shingle_size: int = 5,
        jaccard_threshold: float = 0.80,
    ) -> None:
        if num_perm % num_bands != 0:
            raise ValueError("num_perm must be divisible by num_bands")
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands
        self.shingle_size = shingle_size
        self.jaccard_threshold = jaccard_threshold

        # Deterministic universal hash coefficients (a * x + b) mod p
        self._coeff_a: List[int] = []
        self._coeff_b: List[int] = []
        for i in range(num_perm):
            seed_bytes = hashlib.sha256(f"lumo_minhash_seed_{i}".encode("utf-8")).digest()
            a = (struct.unpack("<Q", seed_bytes[:8])[0] % (self.MERSENNE_PRIME - 1)) + 1
            b = struct.unpack("<Q", seed_bytes[8:16])[0] % self.MERSENNE_PRIME
            self._coeff_a.append(a)
            self._coeff_b.append(b)

    def deduplicate_corpus(
        self, documents: List[Dict[str, str]]
    ) -> Tuple[List[Dict[str, str]], DeduplicationReport]:
        seen_sha256: Set[str] = set()
        seen_line_hashes: Set[str] = set()
        lsh_buckets: Dict[Tuple[int, str], List[ str]] = defaultdict(list)
        doc_signatures: Dict[str, List[int]] = {}
        doc_shingle_sets: Dict[str, Set[int]] = {}

        retained: List[Dict[str, str]] = []
        exact_removed = 0
        near_removed = 0
        boilerplate_lines_stripped = 0
        clusters: List[Tuple[str, str, float]] = []

        for idx, doc in enumerate(documents):
            doc_id = doc.get("id") or f"doc_{idx}"
            raw_text = doc.get("text", "").strip()
            if not raw_text:
                continue

            # Tier 1: Exact SHA-256 Document Deduplication
            norm_text = " ".join(raw_text.lower().split())
            sha_digest = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
            if sha_digest in seen_sha256:
                exact_removed += 1
                continue

            # Tier 2: Line-level boilerplate deduplication for multi-line docs
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            kept_lines: List[str] = []
            for ln in lines:
                if len(ln.split()) >= 8:
                    lh = hashlib.md5(ln.lower().encode("utf-8")).hexdigest()
                    if lh in seen_line_hashes:
                        boilerplate_lines_stripped += 1
                        continue
                    seen_line_hashes.add(lh)
                kept_lines.append(ln)

            cleaned_text = "\n".join(kept_lines).strip()
            if not cleaned_text:
                exact_removed += 1
                continue

            # Tier 3: MinHash + LSH Near-Duplicate Detection
            shingles = self._extract_shingle_hashes(cleaned_text)
            sig = self._compute_minhash_signature(shingles)

            candidate_matches: Set[str] = set()
            for band_idx in range(self.num_bands):
                start = band_idx * self.rows_per_band
                end = start + self.rows_per_band
                band_tuple = tuple(sig[start:end])
                band_hash = hashlib.md5(str(band_tuple).encode("utf-8")).hexdigest()
                bucket_key = (band_idx, band_hash)
                for prior_doc_id in lsh_buckets[bucket_key]:
                    candidate_matches.add(prior_doc_id)

            is_near_dup = False
            for cand_id in candidate_matches:
                est_jaccard = self.estimate_jaccard_from_signatures(sig, doc_signatures[cand_id])
                exact_jaccard = self.compute_exact_jaccard(shingles, doc_shingle_sets[cand_id])
                sim = max(est_jaccard, exact_jaccard)
                if sim >= self.jaccard_threshold:
                    is_near_dup = True
                    near_removed += 1
                    clusters.append((doc_id, cand_id, round(sim, 4)))
                    break

            if is_near_dup:
                continue

            # Register unique document
            seen_sha256.add(sha_digest)
            doc_signatures[doc_id] = sig
            doc_shingle_sets[doc_id] = shingles
            for band_idx in range(self.num_bands):
                start = band_idx * self.rows_per_band
                end = start + self.rows_per_band
                band_hash = hashlib.md5(str(tuple(sig[start:end])).encode("utf-8")).hexdigest()
                lsh_buckets[(band_idx, band_hash)].append(doc_id)

            retained.append({**doc, "id": doc_id, "text": cleaned_text})

        total_in = len(documents)
        removed_total = exact_removed + near_removed
        ratio = round(removed_total / float(max(1, total_in)), 4)

        return retained, DeduplicationReport(
            input_documents=total_in,
            retained_documents=len(retained),
            exact_duplicates_removed=exact_removed,
            near_duplicates_removed=near_removed,
            boilerplate_lines_removed=boilerplate_lines_stripped,
            deduplication_ratio=ratio,
            duplicate_clusters=clusters,
        )

    def _extract_shingle_hashes(self, text: str) -> Set[int]:
        tokens = [w.lower() for w in text.split() if w]
        if len(tokens) < self.shingle_size:
            shingle_strs = [" ".join(tokens)] if tokens else [""]
        else:
            shingle_strs = [
                " ".join(tokens[i : i + self.shingle_size])
                for i in range(len(tokens) - self.shingle_size + 1)
            ]
        return {
            struct.unpack("<I", hashlib.md5(s.encode("utf-8")).digest()[:4])[0]
            for s in shingle_strs
        }

    def _compute_minhash_signature(self, shingle_hashes: Set[int]) -> List[int]:
        if not shingle_hashes:
            return [0] * self.num_perm
        signature: List[int] = []
        for a, b in zip(self._coeff_a, self._coeff_b):
            min_h = min(
                ((a * sh + b) % self.MERSENNE_PRIME) & self.MAX_HASH
                for sh in shingle_hashes
            )
            signature.append(min_h)
        return signature

    @staticmethod
    def estimate_jaccard_from_signatures(sig_a: List[int], sig_b: List[int]) -> float:
        if not sig_a or len(sig_a) != len(sig_b):
            return 0.0
        matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
        return round(matches / float(len(sig_a)), 4)

    @staticmethod
    def compute_exact_jaccard(set_a: Set[int], set_b: Set[int]) -> float:
        if not set_a and not set_b:
            return 1.0
        union_len = len(set_a | set_b)
        return round(len(set_a & set_b) / float(union_len), 4) if union_len > 0 else 0.0
