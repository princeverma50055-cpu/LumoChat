from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

try:  # dual-import-guard
    from .task_decomposer import AtomicSubTask
except ImportError:
    from task_decomposer import AtomicSubTask


@dataclass(order=True)
class PrioritizedReadyTask:
    sort_key: Tuple[int, int, str] = field(init=False)
    slack_ms: int
    estimated_duration_ms: int
    task_id: str
    subtask: AtomicSubTask = field(compare=False)

    def __post_init__(self) -> None:
        # Zero-slack critical-path tasks and shorter tasks scheduled first
        self.sort_key = (self.slack_ms, self.estimated_duration_ms, self.task_id)


class DynamicTaskScheduler:
    """
    Schedules ready DAG subtasks using Critical-Path Slack priority (zero-slack first)
    and tracks dependency completion to unlock downstream tasks immediately.
    """

    def __init__(self, subtasks: List[AtomicSubTask]) -> None:
        self.all_tasks: Dict[str, AtomicSubTask] = {t.task_id: t for t in subtasks}
        self.completed_ids: Set[str] = set()
        self.running_ids: Set[str] = set()
        self.failed_ids: Set[str] = set()
        self._ready_heap: List[PrioritizedReadyTask] = []
        self._enqueued_ids: Set[str] = set()
        self._refresh_ready_queue()

    def pop_ready_batch(self, max_parallel: int = 4) -> List[AtomicSubTask]:
        self._refresh_ready_queue()
        batch: List[AtomicSubTask] = []
        while self._ready_heap and len(batch) < max_parallel:
            item = heapq.heappop(self._ready_heap)
            self.running_ids.add(item.task_id)
            batch.append(item.subtask)
        return batch

    def mark_completed(self, task_id: str) -> List[str]:
        """Marks `task_id` complete and returns newly unlocked task IDs."""
        self.running_ids.discard(task_id)
        self.completed_ids.add(task_id)
        before = set(self._enqueued_ids)
        self._refresh_ready_queue()
        return sorted(self._enqueued_ids - before)

    def mark_failed(self, task_id: str) -> None:
        self.running_ids.discard(task_id)
        self.failed_ids.add(task_id)

    @property
    def is_all_completed(self) -> bool:
        return len(self.completed_ids) == len(self.all_tasks)

    def _refresh_ready_queue(self) -> None:
        for tid, task in self.all_tasks.items():
            if (
                tid in self.completed_ids
                or tid in self.running_ids
                or tid in self.failed_ids
                or tid in self._enqueued_ids
            ):
                continue
            if all(dep in self.completed_ids for dep in task.depends_on):
                heapq.heappush(
                    self._ready_heap,
                    PrioritizedReadyTask(
                        slack_ms=task.slack_ms,
                        estimated_duration_ms=task.estimated_duration_ms,
                        task_id=tid,
                        subtask=task,
                    ),
                )
                self._enqueued_ids.add(tid)
