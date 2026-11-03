from __future__ import annotations

import math
from pathlib import Path
import sys


def _load_optimization_suite():
    root = Path(__file__).resolve().parents[2] / "services" / "ai-research"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import optimization.model_optimizer as mo
    import optimization.pruning_engine as pe
    import optimization.quantization_engine as qe
    return mo, pe, qe


def test_awq_quantization_and_nvidia_2_to_4_structured_sparsity():
    mo, pe, qe = _load_optimization_suite()
    quantizer = qe.QuantizationEngine(group_size=32)
    weights = [math.cos(i * 0.11) for i in range(128)]
    acts = [1.0 + (i % 5) * 0.5 for i in range(128)]

    awq_block = quantizer.quantize_weight_vector(weights, "awq_int4", acts)
    assert awq_block.compression_ratio > 2.5
    assert awq_block.sqnr_db > 15.0

    nf4_block = quantizer.quantize_weight_vector(weights, "nf4")
    assert nf4_block.compression_ratio > 2.5

    # Verify NVIDIA 2:4 sparsity strictly keeps at most 2 non-zeros per 4-element chunk
    pruner = pe.StructuredPruningEngine()
    mat = [weights[i : i + 16] for i in range(0, 128, 16)]
    rep = pruner.apply_nvidia_2_to_4_sparsity(mat)
    assert rep.achieved_sparsity == 0.50
    for row_mask in rep.binary_mask:
        for b in range(0, len(row_mask), 4):
            assert sum(row_mask[b : b + 4]) == 2


def test_end_to_end_model_optimization_pipeline():
    mo, _, _ = _load_optimization_suite()
    pipeline = mo.LumoModelOptimizationPipeline()

    long_prompt = " ".join(
        [f"Section_{i} discusses FastAPI pgvector HNSW indexing latency optimization." for i in range(40)]
    )
    report = pipeline.optimize_and_schedule_inference(
        request_id="opt_req_01",
        tenant_id="tenant_p",
        tier="enterprise",
        prompt=long_prompt,
        query="How do we optimize pgvector HNSW latency in FastAPI?",
        complexity_score=0.78,
        target_context_budget=64,
    )
    assert report.selected_model == "lumo-coder-14b"
    assert report.context_compression_ratio < 1.0
    assert report.kv_cache_blocks_allocated >= 1
    assert report.speculative_speedup_factor > 1.5

if __name__ == "__main__":
    import asyncio as _asyncio
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            if _asyncio.iscoroutinefunction(_fn):
                _asyncio.run(_fn())
            else:
                _fn()
            print(f"[PASS] {_name}")
