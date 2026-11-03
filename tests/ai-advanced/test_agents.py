from __future__ import annotations

from pathlib import Path
import sys
try:
    import pytest
except ImportError:
    import types as _types
    pytest = _types.SimpleNamespace(mark=_types.SimpleNamespace(asyncio=lambda f: f))


def _load_agent_pkg():
    root = Path(__file__).resolve().parents[2] / "services" / "agent-intelligence"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import workflow_engine as we
    import autonomous_planner as ap
    import multi_agent_coordinator as mac
    import human_approval as ha
    return we, ap, mac, ha


def test_astar_planner_and_anomaly_replanning():
    _, ap, _, _ = _load_agent_pkg()
    planner = ap.AutonomousGoalPlanner()

    plan = planner.generate_plan_astar({"goal_received"}, {"goal_verified"})
    assert plan.achievable is True
    op_names = [op.name for op in plan.ordered_operators]
    assert "retrieve_domain_context" in op_names
    assert op_names[-1] == "verify_final_deliverable"

    # Inject sandbox failure anomaly -> planner must insert repair_failed_sandbox
    recovery_plan = planner.replan_on_anomaly(
        current_world_state={"goal_received", "context_grounded", "spec_ready"},
        injected_anomaly_predicates={"sandbox_error_detected"},
        goal_state={"goal_verified"},
    )
    assert recovery_plan.achievable is True
    assert any(op.name == "repair_failed_sandbox" for op in recovery_plan.ordered_operators)


def test_borda_consensus_and_hitl_approval_cryptography():
    _, _, mac, ha = _load_agent_pkg()
    coord = mac.MultiAgentCoordinator()
    res = coord.resolve_multi_agent_consensus(
        proposals=[
            {"proposal_id": "P_FASTAPI", "content": "Use async FastAPI + pgvector"},
            {"proposal_id": "P_FLASK", "content": "Use sync Flask"},
        ],
        agent_rankings={
            "agent_architect_01": ["P_FASTAPI", "P_FLASK"],
            "agent_coder_01": ["P_FASTAPI", "P_FLASK"],
        },
    )
    assert res.winning_proposal_id == "P_FASTAPI"
    assert res.consensus_agreement_ratio > 0.80

    gate = ha.HumanApprovalGate()
    ticket = gate.evaluate_or_request_approval(
        workflow_id="wf_1",
        task_id="ST_CRIT",
        action_summary="Drop production table",
        risk_level="critical",
    )
    assert ticket.status == "pending"
    approved_ticket = gate.submit_human_decision(ticket.ticket_id, "prince_admin", approved=True)
    assert approved_ticket.status == "approved"
    assert gate.verify_approval_token(ticket.ticket_id, approved_ticket.hmac_approval_token or "") is True


@pytest.mark.asyncio
async def test_full_multi_agent_workflow_execution():
    we, _, _, _ = _load_agent_pkg()
    engine = we.LumoAgentWorkflowEngine()
    report = await engine.execute_goal_workflow(
        goal="Implement FastAPI endpoint and verify PostgreSQL repository",
        domain="software_engineering",
        autonomous_auto_approve_high_risk=True,
    )
    assert report.status == "completed"
    assert report.verification_summary["all_passed"] is True
    assert report.critical_path_ms > 0

if __name__ == "__main__":
    import asyncio as _asyncio
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            if _asyncio.iscoroutinefunction(_fn):
                _asyncio.run(_fn())
            else:
                _fn()
            print(f"[PASS] {_name}")
