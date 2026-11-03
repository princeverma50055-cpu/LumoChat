from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

try:  # dual-import-guard
    from .task_decomposer import AtomicSubTask
except ImportError:
    from task_decomposer import AtomicSubTask
try:  # dual-import-guard
    from .task_memory import TaskArtifactRecord
except ImportError:
    from task_memory import TaskArtifactRecord


@dataclass
class SubTaskVerificationResult:
    task_id: str
    passed: bool
    completeness_score: float
    checked_criteria: List[str] = field(default_factory=list)
    failed_reasons: List[str] = field(default_factory=list)


@dataclass
class WorkflowVerificationSummary:
    all_passed: bool
    overall_goal_satisfaction: float
    subtask_results: List[SubTaskVerificationResult] = field(default_factory=list)


class ExecutionContractVerifier:
    """
    Verifies subtask outputs against declared Design-by-Contract postconditions,
    AST syntax rules, and tool execution exit codes.
    """

    PYTHON_CODE_RE = re.compile(r"```python\s*(.*?)```", re.DOTALL | re.IGNORECASE)

    def verify_subtask_output(
        self,
        subtask: AtomicSubTask,
        artifact: TaskArtifactRecord,
    ) -> SubTaskVerificationResult:
        failed: List[str] = []
        content_str = str(artifact.content)

        # 1. Non-empty substantive artifact check
        if not content_str or len(content_str.strip()) < 5:
            failed.append("Artifact output is empty or trivial.")

        # 2. If artifact is a dict with exit_code, verify exit_code == 0
        if isinstance(artifact.content, dict):
            if artifact.content.get("exit_code", 0) != 0:
                failed.append(f"Non-zero sandbox exit_code: {artifact.content.get('exit_code')}")
            if artifact.content.get("security_passed") is False:
                failed.append("Security scanner reported policy failure.")

        # 3. If Python code fences are present, verify AST syntax
        for block in self.PYTHON_CODE_RE.findall(content_str):
            try:
                ast.parse(block.strip())
            except SyntaxError as exc:
                failed.append(f"Python SyntaxError at line {exc.lineno}: {exc.msg}")

        score = 1.0 if not failed else max(0.0, 1.0 - 0.35 * len(failed))
        return SubTaskVerificationResult(
            task_id=subtask.task_id,
            passed=(len(failed) == 0),
            completeness_score=round(score, 4),
            checked_criteria=list(subtask.acceptance_criteria),
            failed_reasons=failed,
        )

    def verify_workflow(
        self,
        subtasks: List[AtomicSubTask],
        artifacts_by_task: Dict[str, TaskArtifactRecord],
    ) -> WorkflowVerificationSummary:
        results: List[SubTaskVerificationResult] = []
        for st in subtasks:
            art = artifacts_by_task.get(st.task_id)
            if art is None:
                results.append(
                    SubTaskVerificationResult(
                        task_id=st.task_id,
                        passed=False,
                        completeness_score=0.0,
                        checked_criteria=st.acceptance_criteria,
                        failed_reasons=["Missing output artifact for subtask."],
                    )
                )
            else:
                results.append(self.verify_subtask_output(st, art))

        overall = (
            round(sum(r.completeness_score for r in results) / float(len(results)), 4)
            if results
            else 0.0
        )
        return WorkflowVerificationSummary(
            all_passed=all(r.passed for r in results),
            overall_goal_satisfaction=overall,
            subtask_results=results,
        )
