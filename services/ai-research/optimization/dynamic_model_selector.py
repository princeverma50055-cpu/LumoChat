from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class BanditArmStats:
    model_slug: str
    pulls: int = 1
    reward_sum: float = 0.85
    reward_sq_sum: float = 0.7225
    ema_ttft_ms: float = 150.0
    ema_tokens_per_sec: float = 65.0

    @property
    def mean_reward(self) -> float:
        return self.reward_sum / float(max(1, self.pulls))

    @property
    def reward_variance(self) -> float:
        mean = self.mean_reward
        return max(1e-4, (self.reward_sq_sum / float(max(1, self.pulls))) - (mean * mean))


class ContextualBanditModelSelector:
    """
    UCB1-Tuned online contextual bandit that adapts model selection based on
    live verification quality rewards and latency SLO constraints.
    """

    def __init__(self, exploration_alpha: float = 0.65) -> None:
        self.exploration_alpha = exploration_alpha
        self.total_pulls: int = 4
        self.arms: Dict[str, BanditArmStats] = {
            "lumo-7b-instruct": BanditArmStats("lumo-7b-instruct", ema_ttft_ms=140.0, ema_tokens_per_sec=75.0),
            "lumo-coder-14b": BanditArmStats("lumo-coder-14b", ema_ttft_ms=230.0, ema_tokens_per_sec=48.0),
            "lumo-local-llama3": BanditArmStats("lumo-local-llama3", ema_ttft_ms=75.0, ema_tokens_per_sec=110.0),
            "lumo-vision-7b": BanditArmStats("lumo-vision-7b", ema_ttft_ms=195.0, ema_tokens_per_sec=55.0),
        }

    def select_model(
        self,
        candidate_models: Optional[List[str]] = None,
        max_ttft_slo_ms: float = 400.0,
    ) -> Tuple[str, Dict[str, float]]:
        candidates = candidate_models or list(self.arms.keys())
        ucb_scores: Dict[str, float] = {}

        for slug in candidates:
            arm = self.arms.get(slug)
            if arm is None:
                continue

            # UCB1-Tuned exploration bonus
            log_n = math.log(max(2, self.total_pulls))
            v_bound = min(0.25, arm.reward_variance + math.sqrt((2.0 * log_n) / arm.pulls))
            exploration = self.exploration_alpha * math.sqrt((log_n / arm.pulls) * v_bound)

            slo_penalty = (
                0.25 if arm.ema_ttft_ms > max_ttft_slo_ms else 0.0
            )
            ucb_scores[slug] = round(arm.mean_reward + exploration - slo_penalty, 4)

        best_model = max(ucb_scores.items(), key=lambda x: x[1])[0]
        return best_model, ucb_scores

    def update_reward(
        self,
        model_slug: str,
        quality_score: float,
        observed_ttft_ms: float,
        observed_tps: float,
    ) -> None:
        arm = self.arms.setdefault(model_slug, BanditArmStats(model_slug))
        self.total_pulls += 1
        arm.pulls += 1

        latency_factor = max(0.5, min(1.0, 250.0 / max(50.0, observed_ttft_ms)))
        composite_reward = max(0.0, min(1.0, 0.75 * quality_score + 0.25 * latency_factor))

        arm.reward_sum += composite_reward
        arm.reward_sq_sum += composite_reward * composite_reward
        arm.ema_ttft_ms = round(0.80 * arm.ema_ttft_ms + 0.20 * observed_ttft_ms, 2)
        arm.ema_tokens_per_sec = round(0.80 * arm.ema_tokens_per_sec + 0.20 * observed_tps, 2)
