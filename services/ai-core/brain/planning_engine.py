from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Set

try:  # dual-import-guard
    from .cognitive_architecture import CognitivePhase, GlobalWorkspaceState, ProcessingMode
except ImportError:
    from cognitive_architecture import CognitivePhase, GlobalWorkspaceState, ProcessingMode


@dataclass
class PlanTaskNode:
    task_id: str
    title: str
    description: str
    required_capability: str  # "context_retrieval", "analytical_synthesis", "code_sandbox", "verification"
    depends_on: List[str] = field(default_factory=list)
    estimated_ms: int = 150
    status: str = "pending"
    output_summary: str = ""


@dataclass
class ExecutionPlanDAG:
    goal: str
    nodes: List[PlanTaskNode]
    topological_waves: List[List[str]]
    critical_path_ms: int


class PlanningEngine:
    """Decomposes complex goals into topologically sorted DAG execution waves."""

    def build_plan(self, state: GlobalWorkspaceState) -> ExecutionPlanDAG:
        start_t = time.perf_counter()
        nodes = self._synthesize_task_nodes(state)
        waves = self.topological_sort_waves(nodes)
        critical_ms = self._estimate_critical_path_ms(nodes, waves)

        plan_dag = ExecutionPlanDAG(
            goal=state.normalized_intent,
            nodes=nodes,
            topological_waves=waves,
            critical_path_ms=critical_ms,
        )

        state.execution_plan = {
            "goal": plan_dag.goal,
            "nodes": [asdict(n) for n in nodes],
            "topological_waves": waves,
            "critical_path_ms": critical_ms,
        }

        elapsed_ms = (time.perf_counter() - start_t) * 1000
        state.record_trace(
            phase=CognitivePhase.PLANNING,
            module="PlanningEngine",
            summary=f"Constructed DAG with {len(nodes)} tasks across {len(waves)} parallel waves (critical_path={critical_ms}ms)",
            latency_ms=elapsed_ms,
            artifacts=state.execution_plan,
        )
        return plan_dag

    def _synthesize_task_nodes(self, state: GlobalWorkspaceState) -> List[PlanTaskNode]:
        nodes: List[PlanTaskNode] = [
            PlanTaskNode(
                task_id="T1_CONTEXT",
                title="Retrieve & Ground Workspace Context",
                description=f"Consolidate working memory and constraints for domain '{state.domain}'.",
                required_capability="context_retrieval",
                depends_on=[],
                estimated_ms=80,
            ),
            PlanTaskNode(
                task_id="T2_DECOMPOSE",
                title="Formulate Analytical Hypotheses",
                description="Break down problem into orthogonal sub-problems and boundary conditions.",
                required_capability="analytical_synthesis",
                depends_on=["T1_CONTEXT"],
                estimated_ms=180,
            ),
        ]

        if state.domain in {"software_engineering", "mathematics_logic"} or state.processing_mode == ProcessingMode.SYSTEM_2_DEEP_TOT:
            nodes.append(
                PlanTaskNode(
                    task_id="T3_FORMAL_SOLVE",
                    title="Execute Deep & Symbolic Verification",
                    description="Validate algorithms, equations, and architectural invariants.",
                    required_capability="code_sandbox",
                    depends_on=["T2_DECOMPOSE"],
                    estimated_ms=240,
                )
            )
            synth_deps = ["T3_FORMAL_SOLVE"]
        else:
            synth_deps = ["T2_DECOMPOSE"]

        nodes.append(
            PlanTaskNode(
                task_id="T4_SYNTHESIZE",
                title="Synthesize Comprehensive Solution",
                description="Assemble structured, citation-backed response adhering to all constraints.",
                required_capability="analytical_synthesis",
                depends_on=synth_deps,
                estimated_ms=220,
            )
        )
        nodes.append(
            PlanTaskNode(
                task_id="T5_VERIFY",
                title="Self-Reflection & Answer Verification",
                description="Audit response for hallucinations, logical contradictions, and completeness.",
                required_capability="verification",
                depends_on=["T4_SYNTHESIZE"],
                estimated_ms=110,
            )
        )
        return nodes

    @staticmethod
    def topological_sort_waves(nodes: List[PlanTaskNode]) -> List[List[str]]:
        """Kahn's algorithm grouped into concurrent execution waves."""
        in_degree: Dict[str, int] = {n.task_id: 0 for n in nodes}
        dependents: Dict[str, List[str]] = {n.task_id: [] for n in nodes}
        valid_ids: Set[str] = set(in_degree.keys())

        for node in nodes:
            for dep in node.depends_on:
                if dep in valid_ids:
                    in_degree[node.task_id] += 1
                    dependents[dep].append(node.task_id)

        current_wave = deque([tid for tid, deg in in_degree.items() if deg == 0])
        waves: List[List[str]] = []
        visited = 0

        while current_wave:
            wave_list = list(current_wave)
            waves.append(wave_list)
            next_wave: deque[str] = deque()

            for tid in wave_list:
                visited += 1
                for child_id in dependents[tid]:
                    in_degree[child_id] -= 1
                    if in_degree[child_id] == 0:
                        next_wave.append(child_id)

            current_wave = next_wave

        if visited != len(nodes):
            raise ValueError("Cycle detected in execution plan DAG.")

        return waves

    @staticmethod
    def _estimate_critical_path_ms(nodes: List[PlanTaskNode], waves: List[List[str]]) -> int:
        node_map = {n.task_id: n.estimated_ms for n in nodes}
        total = 0
        for wave in waves:
            total += max(node_map.get(tid, 100) for tid in wave)
        return total
