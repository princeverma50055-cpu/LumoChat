from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, TypeVar

T = TypeVar("T")


@dataclass
class CurriculumStageState:
    current_step: int
    competence_score: float
    active_context_length: int
    eligible_sample_fraction: float
    difficulty_ceiling: float


class CurriculumScheduler:
    """
    Paces training samples from easy foundational syntax to complex multi-step
    mathematical and architectural reasoning as model competence grows.
    """

    CONTEXT_PROGRESSION = (512, 2048, 8192, 32768)

    def __init__(
        self,
        initial_competence: float = 0.25,
        curriculum_warmup_steps: int = 1000,
        max_context_length: int = 32768,
    ) -> None:
        self.c0 = max(0.05, min(1.0, initial_competence))
        self.warmup_steps = max(1, curriculum_warmup_steps)
        self.max_context_length = max_context_length

    def compute_competence(self, step: int) -> float:
        """Root-competence schedule: c(t) = min(1.0, sqrt(t * (1 - c0^2) / T + c0^2))."""
        if step >= self.warmup_steps:
            return 1.0
        progress = max(0, step) / float(self.warmup_steps)
        val = math.sqrt(progress * (1.0 - self.c0 * self.c0) + (self.c0 * self.c0))
        return round(min(1.0, max(self.c0, val)), 4)

    def get_active_context_length(self, step: int) -> int:
        comp = self.compute_competence(step)
        if comp < 0.40:
            ctx = 512
        elif comp < 0.70:
            ctx = 2048
        elif comp < 0.92:
            ctx = 8192
        else:
            ctx = 32768
        return min(self.max_context_length, ctx)

    def filter_batch_by_competence(
        self,
        samples: List[T],
        difficulty_scores: List[float],
        step: int,
    ) -> Tuple[List[T], CurriculumStageState]:
        competence = self.compute_competence(step)
        selected: List[T] = [
            sample
            for sample, diff in zip(samples, difficulty_scores)
            if diff <= competence
        ]
        if not selected and samples:
            # Always include easiest sample so batch is never empty
            easiest_idx = min(range(len(samples)), key=lambda i: difficulty_scores[i])
            selected = [samples[easiest_idx]]

        fraction = round(len(selected) / float(max(1, len(samples))), 4)
        state = CurriculumStageState(
            current_step=step,
            competence_score=competence,
            active_context_length=self.get_active_context_length(step),
            eligible_sample_fraction=fraction,
            difficulty_ceiling=competence,
        )
        return selected, state
