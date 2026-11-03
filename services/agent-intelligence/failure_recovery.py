from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Dict, List, Optional

CompensatingActionFn = Callable[[], Coroutine[Any, Any, str]]


@dataclass
class SagaCompensationStep:
    task_id: str
    description: str
    handler: CompensatingActionFn


@dataclass
class RecoveryActionPlan:
    strategy: str  # "retry_with_backoff", "switch_fallback_tool", "saga_rollback"
    backoff_delay_ms: float
    fallback_tool: Optional[str] = None
    fallback_agent_role: Optional[str] = None
    saga_rolled_back_tasks: List[str] = field(default_factory=list)


class FailureRecoveryEngine:
    """
    Handles transient and permanent agent/tool failures via Decorrelated Jitter
    Backoff, Fallback Tool Substitution, and Saga Reverse Compensating Rollbacks.
    """

    FALLBACK_TOOL_MAP: Dict[str, str] = {
        "web_search": "library_rag",
        "library_rag": "memory_recall",
        "python_sandbox": "calculator",
    }

    def __init__(
        self,
        max_retries: int = 3,
        base_delay_ms: float = 100.0,
        max_delay_ms: float = 2500.0,
    ) -> None:
        self.max_retries = max_retries
        self.base_delay_ms = base_delay_ms
        self.max_delay_ms = max_delay_ms
        self._saga_log: List[SagaCompensationStep] = []

    def register_saga_compensation(
        self, task_id: str, description: str, handler: CompensatingActionFn
    ) -> None:
        self._saga_log.append(
            SagaCompensationStep(task_id=task_id, description=description, handler=handler)
        )

    def compute_decorrelated_jitter_backoff(
        self, attempt: int, prev_delay_ms: float = 100.0, seed: int = 42
    ) -> float:
        """AWS Architecture Decorrelated Jitter: min(cap, random(base, prev_delay * 3))."""
        rng = random.Random(seed + attempt)
        upper = max(self.base_delay_ms * (2**attempt), prev_delay_ms * 3.0)
        delay = rng.uniform(self.base_delay_ms, upper)
        return round(min(self.max_delay_ms, delay), 2)

    async def decide_and_recover(
        self,
        task_id: str,
        failed_tool: str,
        attempt: int,
        trigger_saga_on_exhaustion: bool = True,
    ) -> RecoveryActionPlan:
        if attempt <= self.max_retries:
            delay = self.compute_decorrelated_jitter_backoff(attempt)
            if attempt == self.max_retries and failed_tool in self.FALLBACK_TOOL_MAP:
                return RecoveryActionPlan(
                    strategy="switch_fallback_tool",
                    backoff_delay_ms=delay,
                    fallback_tool=self.FALLBACK_TOOL_MAP[failed_tool],
                )
            return RecoveryActionPlan(
                strategy="retry_with_backoff",
                backoff_delay_ms=delay,
            )

        rolled_back: List[str] = []
        if trigger_saga_on_exhaustion:
            rolled_back = await self.execute_saga_rollback()

        return RecoveryActionPlan(
            strategy="saga_rollback",
            backoff_delay_ms=0.0,
            saga_rolled_back_tasks=rolled_back,
        )

    async def execute_saga_rollback(self) -> List[str]:
        """Executes registered compensating actions in reverse LIFO order."""
        compensated_ids: List[str] = []
        while self._saga_log:
            step = self._saga_log.pop()
            try:
                await step.handler()
                compensated_ids.append(step.task_id)
            except Exception:
                compensated_ids.append(f"{step.task_id}(compensation_error)")
        return compensated_ids
