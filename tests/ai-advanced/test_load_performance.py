from __future__ import annotations

from pathlib import Path
import sys
try:
    import pytest
except ImportError:
    import types as _types
    pytest = _types.SimpleNamespace(mark=_types.SimpleNamespace(asyncio=lambda f: f))


def _load_obs_and_eval():
    obs_root = Path(__file__).resolve().parents[2] / "services" / "ai-observability"
    eval_root = Path(__file__).resolve().parents[2] / "services" / "ai-evaluation"
    for p in (obs_root, eval_root):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import incident_detector as idet
    import token_analytics as ta
    import benchmark_runner as br
    return idet, ta, br


@pytest.mark.asyncio
async def test_observability_load_telemetry_finops_and_benchmark_runner():
    idet, ta, br = _load_obs_and_eval()
    detector = idet.LumoIncidentDetector()

    # 1. Simulate 100 streaming inference requests for P50/P95/P99 latency & token FinOps
    for i in range(100):
        detector.latency_tracker.record_latency(
            model_slug="lumo-7b-instruct",
            ttft_ms=110.0 + (i % 40),
            mean_itl_ms=14.0 + (i % 5),
            e2e_latency_ms=850.0 + (i * 3.0),
            output_tokens=64,
        )
        detector.token_analytics.record_token_usage(
            ta.TokenUsageEvent(
                request_id=f"req_{i}",
                tenant_id="tenant_enterprise",
                user_id="prince",
                model_slug="lumo-7b-instruct",
                prompt_tokens=512,
                cached_prefix_tokens=256,
                reasoning_tokens=128,
                completion_tokens=256,
                generation_duration_ms=900.0,
            )
        )
        detector.cost_analyzer.attribute_request_cost(
            request_id=f"req_{i}",
            tenant_id="tenant_enterprise",
            model_slug="lumo-7b-instruct",
            prompt_tokens=512,
            cached_tokens=256,
            completion_tokens=384,
            gpu_time_ms=420.0,
        )

    tok_rep = detector.token_analytics.compile_tenant_report("tenant_enterprise")
    assert tok_rep.total_requests == 100
    assert tok_rep.prefix_cache_hit_ratio == 0.50

    finops_rep = detector.cost_analyzer.generate_tenant_finops_report(
        "tenant_enterprise", monthly_subscription_inr_paise=499900
    )
    assert finops_rep.total_cache_savings_inr_rupees > 0.0
    assert finops_rep.gross_margin_percentage > 80.0

    # 2. Evaluate full platform observability snapshot
    obs_snapshot = detector.evaluate_platform_observability(
        model_slug="lumo-7b-instruct",
        total_requests=1000,
        failed_requests=1,
        arrival_rate_rps=10.0,
        mean_service_time_ms=150.0,
    )
    assert obs_snapshot["overall_status"] == "ALL_SYSTEMS_OPERATIONAL"
    assert obs_snapshot["latency_quantiles"]["apdex_score"] >= 0.90

    # 3. Execute full 11-pillar AI Evaluation Benchmark Runner
    runner = br.LumoMasterBenchmarkRunner()
    eval_result = await runner.run_complete_evaluation("lumo-7b-instruct")
    assert eval_result.scorecard.composite_lumo_index >= 80.0
    assert eval_result.scorecard.release_readiness_tier == "PRODUCTION_READY"

if __name__ == "__main__":
    import asyncio as _asyncio
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            if _asyncio.iscoroutinefunction(_fn):
                _asyncio.run(_fn())
            else:
                _fn()
            print(f"[PASS] {_name}")
