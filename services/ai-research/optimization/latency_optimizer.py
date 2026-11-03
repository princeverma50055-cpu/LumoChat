from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class RooflineLatencyProfile:
    regime: str  # "compute_bound_prefill" or "memory_bound_decode"
    arithmetic_intensity_flops_per_byte: float
    ridge_point_flops_per_byte: float
    estimated_ttft_ms: float
    estimated_itl_ms: float
    flash_attention_speedup: float
    cuda_graph_decode_speedup: float


class LatencyOptimizer:
    """
    Provides a sub-millisecond Semantic Prompt Cache and Roofline hardware
    latency profiler for TTFT (Time-To-First-Token) and ITL (Inter-Token Latency).
    """

    def __init__(
        self,
        gpu_peak_tflops: float = 312.0,
        gpu_hbm_bandwidth_gbps: float = 2039.0,  # NVIDIA A100 80GB SXM
        semantic_similarity_threshold: float = 0.94,
    ) -> None:
        self.gpu_peak_flops = gpu_peak_tflops * 1e12
        self.gpu_bandwidth_bytes = gpu_hbm_bandwidth_gbps * 1e9
        self.sim_threshold = semantic_similarity_threshold
        self._cache: Dict[str, Tuple[List[float], str, float]] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def lookup_semantic_cache(
        self, prompt: str, query_embedding: List[float]
    ) -> Optional[Tuple[str, float]]:
        exact_key = hashlib.sha256(prompt.strip().lower().encode("utf-8")).hexdigest()
        if exact_key in self._cache:
            self.cache_hits += 1
            return self._cache[exact_key][1], 1.0

        best_resp: Optional[str] = None
        best_sim = 0.0
        for cached_vec, resp, _ in self._cache.values():
            sim = self._cosine_sim(query_embedding, cached_vec)
            if sim >= self.sim_threshold and sim > best_sim:
                best_sim = sim
                best_resp = resp

        if best_resp is not None:
            self.cache_hits += 1
            return best_resp, round(best_sim, 4)

        self.cache_misses += 1
        return None

    def store_semantic_cache(
        self, prompt: str, query_embedding: List[float], response: str
    ) -> None:
        exact_key = hashlib.sha256(prompt.strip().lower().encode("utf-8")).hexdigest()
        self._cache[exact_key] = (list(query_embedding), response, time.time())

    def profile_roofline_latency(
        self,
        model_params: int = 7_500_000_000,
        bytes_per_param: float = 0.55,  # AWQ INT4 ~ 0.55 bytes/param
        prompt_len: int = 1024,
        batch_size: int = 1,
        use_flash_attention_2: bool = True,
        use_cuda_graphs: bool = True,
    ) -> RooflineLatencyProfile:
        ridge_point = self.gpu_peak_flops / self.gpu_bandwidth_bytes
        model_footprint_bytes = model_params * bytes_per_param

        # Prefill arithmetic intensity: ~ (2 * N * B * L) FLOPs / model_footprint_bytes
        prefill_flops = 2.0 * model_params * batch_size * prompt_len
        prefill_ai = prefill_flops / max(1.0, model_footprint_bytes)
        fa2_speedup = 2.15 if use_flash_attention_2 else 1.0
        ttft_sec = (prefill_flops / (self.gpu_peak_flops * 0.55)) / fa2_speedup

        # Decode arithmetic intensity: (2 * N * B) FLOPs / model_footprint_bytes (Memory-Bandwidth Bound)
        decode_ai = (2.0 * batch_size) / max(0.25, bytes_per_param)
        cuda_graph_speedup = 1.28 if use_cuda_graphs else 1.0
        itl_sec = (model_footprint_bytes / (self.gpu_bandwidth_bytes * 0.78)) / cuda_graph_speedup

        regime = "compute_bound_prefill" if prefill_ai >= ridge_point else "memory_bound_decode"

        return RooflineLatencyProfile(
            regime=regime,
            arithmetic_intensity_flops_per_byte=round(prefill_ai, 2),
            ridge_point_flops_per_byte=round(ridge_point, 2),
            estimated_ttft_ms=round(max(2.0, ttft_sec * 1000.0), 2),
            estimated_itl_ms=round(max(1.0, itl_sec * 1000.0), 2),
            flash_attention_speedup=fa2_speedup,
            cuda_graph_decode_speedup=cuda_graph_speedup,
        )

    @staticmethod
    def _cosine_sim(v1: List[float], v2: List[float]) -> float:
        if not v1 or not v2 or len(v1) != len(v2):
            return 0.0
        dot = sum(a * b for a, b in zip(v1, v2))
        n1 = math.sqrt(sum(a * a for a in v1)) or 1.0
        n2 = math.sqrt(sum(b * b for b in v2)) or 1.0
        return dot / (n1 * n2)
