from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class LearnedPreferenceVector:
    tenant_id: str
    user_id: str
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "code_completeness": 0.92,
            "architectural_rigor": 0.88,
            "verbosity_level": 0.80,
            "structured_formatting": 0.85,
            "mathematical_formalism": 0.72,
            "proactive_next_steps": 0.75,
        }
    )
    learning_rate_eta: float = 0.18
    updates_applied: int = 0


class PreferenceLearningEngine:
    """
    Learns continuous user preference weights across stylistic and technical dimensions
    using Online Exponentiated Gradient (Multiplicative Weights) updates.
    """

    def __init__(self, default_eta: float = 0.18) -> None:
        self.default_eta = default_eta
        self._vectors: Dict[tuple[str, str], LearnedPreferenceVector] = {}

    def get_preferences(self, tenant_id: str, user_id: str) -> LearnedPreferenceVector:
        key = (tenant_id, user_id)
        if key not in self._vectors:
            self._vectors[key] = LearnedPreferenceVector(
                tenant_id=tenant_id,
                user_id=user_id,
                learning_rate_eta=self.default_eta,
            )
        return self._vectors[key]

    def update_preferences(
        self,
        tenant_id: str,
        user_id: str,
        dimension_rewards: Dict[str, float],  # Rewards in [-1.0, +1.0] per dimension
    ) -> LearnedPreferenceVector:
        pref = self.get_preferences(tenant_id, user_id)
        eta = pref.learning_rate_eta

        for dim, reward in dimension_rewards.items():
            if dim not in pref.weights:
                continue
            r_clamped = max(-1.0, min(1.0, reward))
            current_w = pref.weights[dim]

            # Multiplicative logistic update bounded in [0.05, 0.99]
            odds = current_w / max(1e-6, 1.0 - current_w)
            updated_odds = odds * math.exp(eta * r_clamped)
            new_w = updated_odds / (1.0 + updated_odds)
            pref.weights[dim] = round(min(0.99, max(0.05, new_w)), 4)

        pref.updates_applied += 1
        return pref
