from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set


@dataclass
class AtomicSubTask:
    task_id: str
    title: str
    description: str
    required_role: str  # "researcher", "architect", "coder", "verifier", "security_auditor"
    required_tools: List[str] = field(default_factory=list)
    depends_on: List[str] = field(default_factory=list)
    estimated_duration_ms: int = 250
    risk_level: str = "low"  # "low", "medium", "high", "critical"
    acceptance_criteria: List[str] = field(default_factory=list)
    # Critical Path Method (CPM) metrics
    earliest_start_ms: int = 0
    earliest_finish_ms: int = 0
    latest_start_ms: int = 0
    latest_finish_ms: int = 0
    slack_ms: int = 0
    on_critical_path: bool = False


@dataclass
class DecomposedTaskGraph:
    root_goal: str
    subtasks: List[AtomicSubTask]
    execution_waves: List[List[str]]
    critical_path_task_ids: List[str]
    total_critical_path_ms: int
    parallelism_factor: float


class HTNTaskDecomposer:
    """
    Decomposes high-level user goals into a Directed Acyclic Graph (DAG) of
    AtomicSubTasks and computes Critical Path Method (CPM) schedules.
    """

    HIGH_RISK_KEYWORDS = {
        "delete", "drop", "production", "deploy", "payment", "razorpay",
        "revoke", "migration", " billing", "secret", "firewall",
    }

    def decompose_goal(self, goal: str, domain: str = "software_engineering") -> DecomposedTaskGraph:
        clauses = self._extract_semantic_clauses(goal)
        subtasks = self._build_htn_nodes(goal, clauses, domain)
        waves = self._compute_topological_waves(subtasks)
        crit_ids, total_cp_ms = self._compute_critical_path_cpm(subtasks, waves)

        total_serial_ms = sum(t.estimated_duration_ms for t in subtasks) or 1
        parallelism = round(total_serial_ms / float(max(1, total_cp_ms)), 3)

        return DecomposedTaskGraph(
            root_goal=goal.strip(),
            subtasks=subtasks,
            execution_waves=waves,
            critical_path_task_ids=crit_ids,
            total_critical_path_ms=total_cp_ms,
            parallelism_factor=parallelism,
        )

    def _build_htn_nodes(
        self, goal: str, clauses: List[str], domain: str
    ) -> List[AtomicSubTask]:
        is_high_risk = any(k in goal.lower() for k in self.HIGH_RISK_KEYWORDS)

        nodes: List[AtomicSubTask] = [
            AtomicSubTask(
                task_id="ST_01_DISCOVERY",
                title="Context & Knowledge Discovery",
                description=f"Gather grounded RAG docs and constraints for: {goal[:100]}",
                required_role="researcher",
                required_tools=["library_rag", "web_search", "memory_recall"],
                depends_on=[],
                estimated_duration_ms=200,
                risk_level="low",
                acceptance_criteria=["Relevant context retrieved", "Zero unresolved ambiguities"],
            ),
            AtomicSubTask(
                task_id="ST_02_ARCHITECTURE",
                title="System Specification & Contract Design",
                description=f"Design interfaces, schemas, and invariants for domain '{domain}'.",
                required_role="architect",
                required_tools=["memory_recall"],
                depends_on=["ST_01_DISCOVERY"],
                estimated_duration_ms=250,
                risk_level="medium" if is_high_risk else "low",
                acceptance_criteria=["Strict schema definitions", "Tenant isolation verified"],
            ),
        ]

        parallel_impl_ids: List[str] = []
        for idx, clause in enumerate(clauses[:3], start=1):
            tid = f"ST_03_IMPL_{idx}"
            parallel_impl_ids.append(tid)
            nodes.append(
                AtomicSubTask(
                    task_id=tid,
                    title=f"Execute Workstream #{idx}",
                    description=f"Implement and validate component: {clause}",
                    required_role="coder",
                    required_tools=["python_sandbox", "calculator"],
                    depends_on=["ST_02_ARCHITECTURE"],
                    estimated_duration_ms=350 + (idx * 40),
                    risk_level="high" if is_high_risk else "medium",
                    acceptance_criteria=[
                        "Syntactically valid execution",
                        f"Satisfies workstream requirement: {clause[:50]}",
                    ],
                )
            )

        nodes.append(
            AtomicSubTask(
                task_id="ST_04_SECURITY_AUDIT",
                title="Security & Policy Compliance Audit",
                description="Scan generated artifacts for PII, injection vectors, and RBAC violations.",
                required_role="security_auditor",
                required_tools=["security_scanner"],
                depends_on=list(parallel_impl_ids),
                estimated_duration_ms=180,
                risk_level="critical" if is_high_risk else "medium",
                acceptance_criteria=["Zero secret leaks", "Zero policy violations"],
            )
        )

        nodes.append(
            AtomicSubTask(
                task_id="ST_05_FINAL_VERIFICATION",
                title="Integration & Deterministic Verification",
                description="Merge workstreams and verify all acceptance criteria.",
                required_role="verifier",
                required_tools=["python_sandbox"],
                depends_on=["ST_04_SECURITY_AUDIT"],
                estimated_duration_ms=160,
                risk_level="low",
                acceptance_criteria=["All unit checks pass", "Output schema verified"],
            )
        )
        return nodes

    @staticmethod
    def _compute_topological_waves(subtasks: List[AtomicSubTask]) -> List[List[str]]:
        in_degree: Dict[str, int] = {t.task_id: 0 for t in subtasks}
        children: Dict[str, List[str]] = {t.task_id: [] for t in subtasks}
        valid_ids: Set[str] = set(in_degree.keys())

        for t in subtasks:
            for dep in t.depends_on:
                if dep in valid_ids:
                    in_degree[t.task_id] += 1
                    children[dep].append(t.task_id)

        queue = deque([tid for tid, deg in in_degree.items() if deg == 0])
        waves: List[List[str]] = []
        visited = 0

        while queue:
            wave = list(queue)
            waves.append(wave)
            next_q: deque[str] = deque()
            for tid in wave:
                visited += 1
                for child_id in children[tid]:
                    in_degree[child_id] -= 1
                    if in_degree[child_id] == 0:
                        next_q.append(child_id)
            queue = next_q

        if visited != len(subtasks):
            raise ValueError("Cyclic dependency detected in HTN task graph.")
        return waves

    @staticmethod
    def _compute_critical_path_cpm(
        subtasks: List[AtomicSubTask], waves: List[List[str]]
    ) -> tuple[List[str], int]:
        task_map = {t.task_id: t for t in subtasks}

        # Forward Pass: Earliest Start (ES) and Earliest Finish (EF)
        for wave in waves:
            for tid in wave:
                t = task_map[tid]
                t.earliest_start_ms = max(
                    (task_map[dep].earliest_finish_ms for dep in t.depends_on if dep in task_map),
                    default=0,
                )
                t.earliest_finish_ms = t.earliest_start_ms + t.estimated_duration_ms

        project_duration = max((t.earliest_finish_ms for t in subtasks), default=0)

        # Build reverse dependents map for Backward Pass
        dependents: Dict[str, List[str]] = {t.task_id: [] for t in subtasks}
        for t in subtasks:
            for dep in t.depends_on:
                if dep in dependents:
                    dependents[dep].append(t.task_id)

        # Backward Pass: Latest Finish (LF), Latest Start (LS), and Slack
        for wave in reversed(waves):
            for tid in wave:
                t = task_map[tid]
                child_ids = dependents[tid]
                t.latest_finish_ms = (
                    min(task_map[cid].latest_start_ms for cid in child_ids)
                    if child_ids
                    else project_duration
                )
                t.latest_start_ms = t.latest_finish_ms - t.estimated_duration_ms
                t.slack_ms = t.latest_start_ms - t.earliest_start_ms
                t.on_critical_path = (t.slack_ms == 0)

        crit_ids = [t.task_id for t in subtasks if t.on_critical_path]
        return crit_ids, project_duration

    @staticmethod
    def _extract_semantic_clauses(goal: str) -> List[str]:
        parts = [
            p.strip()
            for p in re.split(r"(?:,\s+and\s+|\s+and\s+|;\s+|\.\s+|\n+)", goal)
            if len(p.strip()) >= 6
        ]
        return parts if parts else [goal.strip()]
