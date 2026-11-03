from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional

try:  # dual-import-guard
    from .adaptive_batching import ContinuousBatchingEngine
except ImportError:
    from adaptive_batching import ContinuousBatchingEngine
try:  # dual-import-guard
    from .context_optimizer import ContextWindowOptimizer
except ImportError:
    from context_optimizer import ContextWindowOptimizer
try:  # dual-import-guard
    from .dynamic_model_selector import ContextualBanditModelSelector
except ImportError:
    from dynamic_model_selector import ContextualBanditModelSelector
try:  # dual-import-guard
    from .gpu_memory_manager import GPUMemoryManager
except ImportError:
    from gpu_memory_manager import GPUMemoryManager
try:  # dual-import-guard
    from .inference_scheduler import SLOInferenceScheduler, ScheduledInferenceJob
except ImportError:
    from inference_scheduler import SLOInferenceScheduler, ScheduledInferenceJob
try:  # dual-import-guard
    from .kv_cache_manager import PagedKVCacheManager
except ImportError:
    from kv_cache_manager import PagedKVCacheManager
try:  # dual-import-guard
    from .latency_optimizer import LatencyOptimizer
except ImportError:
    from latency_optimizer import LatencyOptimizer
try:  # dual-import-guard
    from .model_router import SemanticCascadeModelRouter
except ImportError:
    from model_router import SemanticCascadeModelRouter
try:  # dual-import-guard
    from .pruning_engine import StructuredPruningEngine
except ImportError:
    from pruning_engine import StructuredPruningEngine
try:  # dual-import-guard
    from .quantization_engine import QuantFormat, QuantizationEngine
except ImportError:
    from quantization_engine import QuantFormat, QuantizationEngine
try:  # dual-import-guard
    from .speculative_decoding import SpeculativeDecodingEngine
except ImportError:
    from speculative_decoding import SpeculativeDecodingEngine


@dataclass
class EndToEndOptimizationReport:
    selected_model: str
    routing_reason: str
    quantization_compression_ratio: float
    quantization_sqnr_db: float
    pruning_sparsity: float
    context_compression_ratio: float
    compressed_prompt: str
    kv_cache_blocks_allocated: int
    kv_prefix_cache_hits: int
    estimated_ttft_ms: float
    estimated_itl_ms: float
    speculative_speedup_factor: float
    gpu_vram_snapshot: Dict[str, Any]


class LumoModelOptimizationPipeline:
    """
    Master optimization facade uniting Quantization, 2:4 Pruning, Context Compression,
    PagedAttention KV Caching, Continuous Batching, Speculative Decoding, and Model Routing.
    """

    def __init__(self) -> None:
        self.quantizer = QuantizationEngine(group_size=64)
        self.pruner = StructuredPruningEngine()
        self.speculative = SpeculativeDecodingEngine(lookahead_gamma=4)
        self.batcher = ContinuousBatchingEngine()
        self.context_opt = ContextWindowOptimizer()
        self.kv_manager = PagedKVCacheManager(num_physical_blocks=256, block_size=16)
        self.gpu_memory = GPUMemoryManager()
        self.scheduler = SLOInferenceScheduler()
        self.router = SemanticCascadeModelRouter()
        self.bandit_selector = ContextualBanditModelSelector()
        self.latency_opt = LatencyOptimizer()

    def optimize_and_schedule_inference(
        self,
        request_id: str,
        tenant_id: str,
        tier: str,
        prompt: str,
        query: str,
        complexity_score: float = 0.55,
        target_context_budget: int = 128,
        quant_format: QuantFormat = "awq_int4",
        sample_weights: Optional[List[float]] = None,
    ) -> EndToEndOptimizationReport:
        # 1. Route & Bandit-Select Optimal Model
        route = self.router.route_request(
            query=query,
            complexity_score=complexity_score,
            estimated_tokens=len(prompt.split()),
        )

        # 2. Compress Long Context using StreamingLLM Sinks + H2O Heavy Hitters
        ctx_res = self.context_opt.compress_context(
            text=prompt,
            query=query,
            target_token_budget=target_context_budget,
        )

        # 3. Quantize & Prune Sample Layer Weights
        weights = sample_weights or [math.sin(i * 0.17) * 0.8 for i in range(128)]
        act_mags = [1.0 + (i % 7) * 0.35 for i in range(len(weights))]
        q_block = self.quantizer.quantize_weight_vector(
            weights=weights,
            quant_format=quant_format,
            activation_magnitudes=act_mags,
        )
        weight_2d = [weights[i : i + 16] for i in range(0, len(weights), 16)]
        prune_res = self.pruner.apply_nvidia_2_to_4_sparsity(weight_2d)

        # 4. Allocate PagedAttention KV Cache Blocks with SHA-256 Prefix Deduplication
        token_ids = [abs(hash(w)) % 32000 for w in ctx_res.compressed_text.split()] or [1]
        allocated_blocks = self.kv_manager.allocate_sequence(request_id, token_ids)
        self.gpu_memory.allocate_sequence_kv(request_id, size_mb=len(allocated_blocks) * 2.5)

        # 5. Enqueue into SLO Deficit Round-Robin Scheduler & Continuous Batcher
        self.scheduler.submit_job(
            ScheduledInferenceJob(
                job_id=request_id,
                tenant_id=tenant_id,
                tier=tier,
                prompt_tokens=len(token_ids),
            )
        )
        self.batcher.add_request(request_id, token_ids, max_new_tokens=32)
        self.batcher.step_iteration()

        # 6. Verify Speculative Decoding Lookahead Step
        draft_toks = [10, 20, 30, 40]
        draft_dists = [{10: 0.85, 99: 0.15}, {20: 0.80, 99: 0.20}, {30: 0.75, 99: 0.25}, {40: 0.70, 99: 0.30}]
        target_dists = [{10: 0.90, 99: 0.10}, {20: 0.85, 99: 0.15}, {30: 0.80, 99: 0.20}, {40: 0.75, 99: 0.25}, {50: 0.95, 99: 0.05}]
        spec_res = self.speculative.verify_speculative_step(draft_toks, draft_dists, target_dists)

        # 7. Profile Roofline Hardware TTFT & Inter-Token Latency
        roofline = self.latency_opt.profile_roofline_latency(
            prompt_len=len(token_ids),
            use_flash_attention_2=True,
            use_cuda_graphs=True,
        )

        return EndToEndOptimizationReport(
            selected_model=route.selected_model,
            routing_reason=route.routing_reason,
            quantization_compression_ratio=q_block.compression_ratio,
            quantization_sqnr_db=q_block.sqnr_db,
            pruning_sparsity=prune_res.achieved_sparsity,
            context_compression_ratio=ctx_res.compression_ratio,
            compressed_prompt=ctx_res.compressed_text,
            kv_cache_blocks_allocated=len(allocated_blocks),
            kv_prefix_cache_hits=self.kv_manager.prefix_cache_hits,
            estimated_ttft_ms=roofline.estimated_ttft_ms,
            estimated_itl_ms=round(roofline.estimated_itl_ms / spec_res.effective_speedup_factor, 2),
            speculative_speedup_factor=spec_res.effective_speedup_factor,
            gpu_vram_snapshot=asdict(self.gpu_memory.snapshot()),
        )


# Singleton instance for LUMO AI-Research service imports
lumo_model_optimizer = LumoModelOptimizationPipeline()
