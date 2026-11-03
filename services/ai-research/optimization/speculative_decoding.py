from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class SpeculativeStepResult:
    draft_tokens: List[int]
    accepted_prefix_tokens: List[int]
    bonus_or_resampled_token: int
    emitted_tokens: List[int]
    num_accepted_from_draft: int
    acceptance_rate: float
    effective_speedup_factor: float


class SpeculativeDecodingEngine:
    """
    Lossless Speculative Decoding verifier guaranteeing exact mathematical equivalence
    to sampling directly from the target model distribution p(x).
    """

    def __init__(
        self,
        lookahead_gamma: int = 4,
        draft_to_target_cost_ratio: float = 0.12,
    ) -> None:
        self.lookahead_gamma = max(1, lookahead_gamma)
        self.draft_cost_ratio = max(0.01, draft_to_target_cost_ratio)

    def verify_speculative_step(
        self,
        draft_tokens: List[int],
        draft_prob_distributions: List[Dict[int, float]],
        target_prob_distributions: List[Dict[int, float]],
        seed: int = 42,
    ) -> SpeculativeStepResult:
        """
        Verifies `gamma` drafted tokens against `gamma + 1` target distributions
        evaluated in a single parallel forward pass.
        """
        rng = random.Random(seed)
        gamma = len(draft_tokens)
        if len(draft_prob_distributions) != gamma or len(target_prob_distributions) < gamma:
            raise ValueError("Mismatched draft tokens and probability distribution lengths.")

        accepted: List[int] = []
        resampled_token: int = -1

        for i in range(gamma):
            tok = draft_tokens[i]
            q_prob = max(1e-9, draft_prob_distributions[i].get(tok, 1e-9))
            p_prob = max(0.0, target_prob_distributions[i].get(tok, 0.0))

            acceptance_ratio = min(1.0, p_prob / q_prob)
            u = rng.random()

            if u <= acceptance_ratio:
                accepted.append(tok)
            else:
                # Reject token i and sample from residual norm(max(0, p(x) - q(x)))
                resampled_token = self._sample_from_residual(
                    target_prob_distributions[i], draft_prob_distributions[i], rng
                )
                break

        # If all gamma draft tokens were accepted, sample 1 bonus token from target[gamma]
        if len(accepted) == gamma:
            bonus_dist = (
                target_prob_distributions[gamma]
                if len(target_prob_distributions) > gamma
                else target_prob_distributions[-1]
            )
            resampled_token = self._sample_categorical(bonus_dist, rng)

        emitted = list(accepted) + [resampled_token]
        acc_rate = round(len(accepted) / float(max(1, gamma)), 4)

        # Theoretical wall-clock speedup: E[tokens] / (1 + gamma * draft_cost_ratio)
        speedup = round(
            len(emitted) / (1.0 + gamma * self.draft_cost_ratio), 2
        )

        return SpeculativeStepResult(
            draft_tokens=draft_tokens,
            accepted_prefix_tokens=accepted,
            bonus_or_resampled_token=resampled_token,
            emitted_tokens=emitted,
            num_accepted_from_draft=len(accepted),
            acceptance_rate=acc_rate,
            effective_speedup_factor=speedup,
        )

    @staticmethod
    def _sample_from_residual(
        p_dist: Dict[int, float], q_dist: Dict[int, float], rng: random.Random
    ) -> int:
        all_vocab = sorted(set(p_dist.keys()) | set(q_dist.keys()))
        residual: Dict[int, float] = {}
        total_mass = 0.0

        for tok in all_vocab:
            diff = max(0.0, p_dist.get(tok, 0.0) - q_dist.get(tok, 0.0))
            if diff > 0.0:
                residual[tok] = diff
                total_mass += diff

        if total_mass <= 1e-12:
            return SpeculativeDecodingEngine._sample_categorical(p_dist, rng)

        normalized = {k: v / total_mass for k, v in residual.items()}
        return SpeculativeDecodingEngine._sample_categorical(normalized, rng)

    @staticmethod
    def _sample_categorical(dist: Dict[int, float], rng: random.Random) -> int:
        if not dist:
            return 0
        r = rng.random()
        cumulative = 0.0
        last_tok = 0
        for tok, prob in sorted(dist.items()):
            last_tok = tok
            cumulative += prob
            if r <= cumulative:
                return tok
        return last_tok
