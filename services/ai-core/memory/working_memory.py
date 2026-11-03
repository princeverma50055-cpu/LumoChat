from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class WorkingMemoryItem:
    item_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    modality: str = "phonological_text"  # "phonological_text", "visuospatial", "episodic_buffer", "goal_stack"
    role: str = "context"
    content: str = ""
    token_estimate: int = 0
    salience: float = 0.80
    pinned_in_attention: bool = False
    created_at_ts: float = field(default_factory=time.time)
    last_touched_ts: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.token_estimate <= 0:
            self.token_estimate = max(1, int(len(self.content.split()) * 1.35))

    def attention_priority(self, now: Optional[float] = None) -> float:
        if self.pinned_in_attention:
            return 10.0
        current = now if now is not None else time.time()
        recency = 1.0 / (1.0 + max(0.0, current - self.last_touched_ts) * 0.02)
        return round(0.65 * self.salience + 0.35 * recency, 4)


class WorkingMemoryBuffer:
    """
    Capacity-bounded working memory workspace with token budgeting and
    automatic eviction spill-over for consolidation into Episodic Memory.
    """

    def __init__(self, max_slots: int = 12, max_token_budget: int = 4096) -> None:
        self.max_slots = max_slots
        self.max_token_budget = max_token_budget
        self._items: Dict[str, WorkingMemoryItem] = {}
        self.active_goals: List[str] = []
        self.evicted_overflow_log: List[WorkingMemoryItem] = []

    @property
    def current_token_usage(self) -> int:
        return sum(item.token_estimate for item in self._items.values())

    def push(
        self,
        content: str,
        role: str = "context",
        modality: str = "phonological_text",
        salience: float = 0.80,
        pinned: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[WorkingMemoryItem, List[WorkingMemoryItem]]:
        """Inserts a new item and returns (inserted_item, evicted_items)."""
        item = WorkingMemoryItem(
            modality=modality,
            role=role,
            content=content.strip(),
            salience=max(0.0, min(1.0, salience)),
            pinned_in_attention=pinned,
            metadata=metadata or {},
        )
        self._items[item.item_id] = item
        evicted = self._enforce_capacity_and_budget()
        return item, evicted

    def push_goal(self, goal_statement: str) -> None:
        cleaned = goal_statement.strip()
        if cleaned and cleaned not in self.active_goals:
            self.active_goals.append(cleaned)
            self.push(
                content=f"[ACTIVE GOAL] {cleaned}",
                role="system_goal",
                modality="goal_stack",
                salience=0.99,
                pinned=True,
            )

    def get_focused_items(self, top_k: int = 8) -> List[WorkingMemoryItem]:
        now = time.time()
        ranked = sorted(
            self._items.values(),
            key=lambda x: x.attention_priority(now),
            reverse=True,
        )
        for item in ranked[:top_k]:
            item.last_touched_ts = now
        return ranked[:top_k]

    def compile_prompt_window(self, token_limit: Optional[int] = None) -> str:
        budget = token_limit or self.max_token_budget
        now = time.time()
        ranked = sorted(
            self._items.values(),
            key=lambda x: x.attention_priority(now),
            reverse=True,
        )

        selected_lines: List[str] = []
        used_tokens = 0
        for item in ranked:
            if used_tokens + item.token_estimate > budget and not item.pinned_in_attention:
                continue
            selected_lines.append(
                f"[{item.modality.upper()} | {item.role} | pri={item.attention_priority(now):.2f}] {item.content}"
            )
            used_tokens += item.token_estimate

        return "\n".join(selected_lines)

    def drain_evicted_overflow(self) -> List[WorkingMemoryItem]:
        drained = list(self.evicted_overflow_log)
        self.evicted_overflow_log.clear()
        return drained

    def _enforce_capacity_and_budget(self) -> List[WorkingMemoryItem]:
        now = time.time()
        evicted: List[WorkingMemoryItem] = []

        while (
            len(self._items) > self.max_slots
            or self.current_token_usage > self.max_token_budget
        ):
            unpinned = [i for i in self._items.values() if not i.pinned_in_attention]
            if not unpinned:
                break
            victim = min(unpinned, key=lambda x: x.attention_priority(now))
            self._items.pop(victim.item_id, None)
            evicted.append(victim)
            self.evicted_overflow_log.append(victim)

        return evicted
