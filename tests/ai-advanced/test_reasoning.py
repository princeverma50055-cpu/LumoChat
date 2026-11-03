from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
try:
    import pytest
except ImportError:
    import types as _types
    pytest = _types.SimpleNamespace(mark=_types.SimpleNamespace(asyncio=lambda f: f))


def _load_brain_pkg():
    root = Path(__file__).resolve().parents[2] / "services" / "ai-core"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import brain.brain_engine as be
    import brain.cognitive_architecture as ca
    import brain.deep_reasoning as dr
    import brain.logical_reasoner as lr
    import brain.decision_engine as de
    return be, ca, dr, lr, de


def test_cognitive_mode_routing_and_working_memory_pruning():
    _, ca, _, _, _ = _load_brain_pkg()
    mgr = ca.CognitiveArchitectureManager()

    fast_state = mgr.initialize_workspace("Hello world")
    assert fast_state.processing_mode == ca.ProcessingMode.SYSTEM_1_FAST

    deep_query = (
        "Architect and prove a distributed PostgreSQL async concurrency algorithm "
        "to prevent deadlock trade-offs in production:\n```python\ndef solve(): pass\n```"
    )
    deep_state = mgr.initialize_workspace(deep_query, rag_Snippets=["HNSW index snippet"])
    assert deep_state.processing_mode == ca.ProcessingMode.SYSTEM_2_DEEP_TOT
    assert deep_state.domain in {"software_engineering", "systems_architecture"}

    for i in range(25):
        deep_state.add_memory_slot(f"Slot {i}", source="test", salience=0.5 + (i * 0.01))
    assert len(deep_state.working_memory) <= deep_state.max_Working_memory_slots


def test_tree_of_thoughts_mcts_and_topsis_decision():
    _, ca, dr, _, de = _load_brain_pkg()
    mgr = ca.CognitiveArchitectureManager()
    state = mgr.initialize_workspace(
        "Design a fault-tolerant distributed microservice algorithm with security trade-offs"
    )

    tot_engine = dr.DeepReasoningEngine()
    tot_res = tot_engine.explore_tree_of_thoughts(state, mcts_iterations=12)
    assert tot_res.total_nodes_explored >= 7
    assert 0.70 <= tot_res.best_q_value <= 1.0
    assert len(state.candidate_solutions) == 3

    dec_engine = de.DecisionEngine()
    outcome = dec_engine.select_optimal_decision(state)
    assert outcome.winning_option.topsis_score > 0.0
    assert state.selected_decision["winning_strategy"] == outcome.winning_option.strategy_name


def test_logical_reasoner_equation_and_contradiction_detection():
    _, ca, _, lr, _ = _load_brain_pkg()
    state = ca.GlobalWorkspaceState(constraints=["must run without blocking"])
    logic = lr.LogicalReasoner()

    valid_report = logic.validate_logic(state, "The throughput is 120 + 80 = 200 requests/sec.")
    assert valid_report.is_consistent is True
    assert "120 + 80 = 200" in valid_report.verified_equations

    bad_report = logic.validate_logic(
        state,
        "The service is synchronous and is asynchronous. Also 50 + 50 = 120.",
    )
    assert bad_report.is_consistent is False
    assert len(bad_report.failed_equations) == 1
    assert len(bad_report.contradictions_found) >= 1


@pytest.mark.asyncio
async def test_end_to_end_brain_self_healing_pipeline():
    be, _, _, _, _ = _load_brain_pkg()
    engine = be.LumoBrainEngine()

    async def _stub_llm(_sys: str, _usr: str) -> str:
        return (
            "### Verified Architecture\n"
            "Throughput equation: 40 * 2 = 99 (will be self-healed by BrainEngine).\n"
            "```python\ndef check_health() -> bool:\n    return True\n```"
        )

    resp = await engine.think_and_respond(
        query="Design and verify an async health check service in Python",
        tenant_id="tenant_alpha",
        user_id="user_01",
        rag_snippets=["FastAPI async health probe specification"],
        llm_fn=_stub_llm,
    )
    assert resp.is_verified is True
    assert resp.logic_consistent is True
    assert "40 * 2 = 80" in resp.final_answer
    assert 0.50 <= resp.calibrated_confidence <= 1.0

if __name__ == "__main__":
    import asyncio as _asyncio
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            if _asyncio.iscoroutinefunction(_fn):
                _asyncio.run(_fn())
            else:
                _fn()
            print(f"[PASS] {_name}")
