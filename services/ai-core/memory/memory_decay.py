from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class MemoryLifecycleState:
    memory_id: str
    created_at_ts: float = field(default_factory=time.time)
    last_accessed_ts: float = field(default_factory=time.time)
    access_timestamps: List[float] = field(default_factory=list)
    access_count: int = 1
    importance_score: float = 0.70
    emotional_valence: float = 0.50
    stability_half_life_sec: float = 86400.0 * 7.0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.access_timestamps:
            self.access_timestamps.append(self.created_at_ts)


@dataclass
class DecayEvaluationResult:
    memory_id: str
    retention_probability: float
    act_r_activation: float
    combined_vitality: float
    should_prune: bool
    should_consolidate: bool


class MemoryDecayEngine:
    """
    Governs memory retention, spaced-repetition reinforcement, and garbage
    collection using Ebbinghaus retention curves and ACT-R activation.
    """

    def __init__(
        self,
        act_r_decay_d: float = 0.5,
        prune_threshold: float = 0.14,
        consolidation_threshold: float = 0.78,
    ) -> None:
        self.act_r_decay_d = act_r_decay_d
        self.prune_threshold = prune_threshold
        self.consolidation_threshold = consolidation_threshold

    def compute_ebbinghaus_retention(
        self,
        state: MemoryLifecycleState,
        current_ts: Optional[float] = None,
    ) -> float:
        """Computes retention as exp(-elapsed / effective_stability)."""
        if state.pinned:
            return 1.0

        now = current_ts if current_ts is not None else time.time()
        elapsed = max(0.0, now - state.last_accessed_ts)

        repetition_multiplier = (
            1.0 + math.log1p(max(0, state.access_count - 1)) * 0.85
        )
        salience_multiplier = (
            0.6
            + (0.8 * state.importance_score)
            + (0.4 * state.emotional_valence)
        )
        effective_stability = max(
            60.0,
            state.stability_half_life_sec
            * repetition_multiplier
            * salience_multiplier,
        )

        retention = math.exp(-elapsed / effective_stability)
        return round(min(1.0, max(0.0, retention)), 4)

    def compute_act_r_activation(
        self,
        state: MemoryLifecycleState,
        current_ts: Optional[float] = None,
    ) -> float:
        """
        Computes ACT-R base-level activation and squashes it into [0, 1].
        """
        if state.pinned:
            return 1.0

        now = current_ts if current_ts is not None else time.time()
        history = state.access_timestamps[-25:]
        power_sum = 0.0

        for t_j in history:
            age_hours = max(0.01, (now - t_j) / 3600.0)
            power_sum += math.pow(age_hours, -self.act_r_decay_d)

        raw_b = math.log(max(1e-9, power_sum))
        normalized = 1.0 / (1.0 + math.exp(-raw_b))
        return round(normalized, 4)

    def evaluate_vitality(
        self,
        state: MemoryLifecycleState,
        current_ts: Optional[float] = None,
    ) -> DecayEvaluationResult:
        now = current_ts if current_ts is not None else time.time()
        retention = self.compute_ebbinghaus_retention(state, now)
        act_r = self.compute_act_r_activation(state, now)

        vitality = round(
            0.45 * retention
            + 0.35 * act_r
            + 0.20 * state.importance_score,
            4,
        )
        if state.pinned:
            vitality = 1.0

        should_prune = (
            not state.pinned and vitality < self.prune_threshold
        )
        should_consolidate = (
            state.access_count >= 3 or state.importance_score >= 0.80
        ) and vitality >= self.consolidation_threshold

        return DecayEvaluationResult(
            memory_id=state.memory_id,
            retention_probability=retention,
            act_r_activation=act_r,
            combined_vitality=vitality,
            should_prune=should_prune,
            should_consolidate=should_consolidate,
        )

    @staticmethod
    def reinforce_on_access(
        state: MemoryLifecycleState,
        importance_boost: float = 0.03,
        current_ts: Optional[float] = None,
    ) -> MemoryLifecycleState:
        """Expands memory stability when the memory is successfully recalled."""
        now = current_ts if current_ts is not None else time.time()
        interval_since_last = max(1.0, now - state.last_accessed_ts)

        spacing_bonus = min(
            2.5,
            1.15 + math.log1p(interval_since_last / 3600.0) * 0.12,
        )
        state.stability_half_life_sec = min(
            86400.0 * 365.0,
            state.stability_half_life_sec * spacing_bonus,
        )
        state.access_count += 1
        state.last_accessed_ts = now
        state.access_timestamps.append(now)
        state.importance_score = round(
            min(1.0, state.importance_score + importance_boost),
            4,
        )
        return state
