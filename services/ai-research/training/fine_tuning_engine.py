from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Tuple

AlignmentAlgorithm = Literal["dpo", "simpo", "orpo"]


@dataclass
class DoRALayerAdapter:
    layer_name: str
    in_features: int
    out_features: int
    rank: int = 16
    alpha: float = 32.0
    magnitude_vector: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.magnitude_vector:
            self.magnitude_vector = [1.0] * self.out_features

    @property
    def trainable_parameters(self) -> int:
        # LoRA A (in x r) + LoRA B (r x out) + DoRA magnitude vector m (out)
        return (self.in_features * self.rank) + (self.rank * self.out_features) + self.out_features

    def apply_dora_directional_update(
        self,
        base_col_norm: float,
        delta_col_norm: float,
        magnitude_scalar: float = 1.0,
    ) -> float:
        """Computes normalized directional scale m / ||W_0 + (alpha/r)BA||_c."""
        scaling = self.alpha / float(max(1, self.rank))
        combined_norm = math.sqrt(base_col_norm**2 + (scaling * delta_col_norm) ** 2) + 1e-8
        return round(magnitude_scalar / combined_norm, 6)


@dataclass
class AlignmentStepMetrics:
    step: int
    algorithm: AlignmentAlgorithm
    loss: float
    chosen_reward: float
    rejected_reward: float
    reward_margin: float
    reward_accuracy: float


class LumoFineTuningEngine:
    """
    Unified Post-Training Alignment Engine supporting DoRA, QLoRA, DPO,
    Reference-Free SimPO, and Odds-Ratio Preference Optimization (ORPO).
    """

    def __init__(
        self,
        algorithm: AlignmentAlgorithm = "simpo",
        beta: float = 2.0,
        simpo_gamma_margin: float = 0.5,
        orpo_lambda: float = 0.25,
    ) -> None:
        self.algorithm = algorithm
        self.beta = beta
        self.simpo_gamma_margin = simpo_gamma_margin
        self.orpo_lambda = orpo_lambda

    @staticmethod
    def _log_sigmoid(x: float) -> float:
        if x >= 0:
            return -math.log(1.0 + math.exp(-x))
        return x - math.log(1.0 + math.exp(x))

    def compute_simpo_loss(
        self,
        chosen_sum_logp: float,
        chosen_len: int,
        rejected_sum_logp: float,
        rejected_len: int,
    ) -> Tuple[float, float, float]:
        """
        Reference-free SimPO loss:
        L_SimPO = -log sigmoid( (beta / |y_w|) log pi(y_w|x) - (beta / |y_l|) log pi(y_l|x) - gamma )
        """
        r_chosen = (self.beta / float(max(1, chosen_len))) * chosen_sum_logp
        r_rejected = (self.beta / float(max(1, rejected_len))) * rejected_sum_logp
        margin = r_chosen - r_rejected
        logit = margin - self.simpo_gamma_margin
        loss = -self._log_sigmoid(logit)
        return round(loss, 6), round(r_chosen, 6), round(r_rejected, 6)

    def compute_orpo_loss(
        self,
        sft_nll_loss: float,
        chosen_avg_logp: float,
        rejected_avg_logp: float,
    ) -> Tuple[float, float]:
        """
        Monolithic ORPO loss: L_ORPO = L_SFT - lambda * log sigmoid( log(odds_w / odds_l) )
        where odds(y|x) = P(y|x) / (1 - P(y|x)).
        """
        p_w = min(0.9999, max(1e-6, math.exp(chosen_avg_logp)))
        p_l = min(0.9999, max(1e-6, math.exp(rejected_avg_logp)))

        log_odds_w = math.log(p_w / (1.0 - p_w))
        log_odds_l = math.log(p_l / (1.0 - p_l))
        log_odds_ratio = log_odds_w - log_odds_l

        or_loss = -self._log_sigmoid(log_odds_ratio)
        total_loss = sft_nll_loss + (self.orpo_lambda * or_loss)
        return round(total_loss, 6), round(log_odds_ratio, 6)

    def run_alignment_epoch(
        self, preference_batch: List[Dict[str, float | int]]
    ) -> List[AlignmentStepMetrics]:
        metrics: List[AlignmentStepMetrics] = []
        for idx, item in enumerate(preference_batch, start=1):
            c_logp = float(item.get("chosen_logp", -12.0))
            r_logp = float(item.get("rejected_logp", -18.0))
            c_len = int(item.get("chosen_len", 16))
            r_len = int(item.get("rejected_len", 16))

            if self.algorithm == "simpo":
                loss, rw, rl = self.compute_simpo_loss(c_logp, c_len, r_logp, r_len)
            elif self.algorithm == "orpo":
                sft_nll = -c_logp / float(max(1, c_len))
                loss, margin = self.compute_orpo_loss(
                    sft_nll, c_logp / max(1, c_len), r_logp / max(1, r_len)
                )
                rw, rl = margin, 0.0
            else:
                # Standard DPO with reference logp baseline
                ref_c = float(item.get("ref_chosen_logp", c_logp - 0.4))
                ref_r = float(item.get("ref_rejected_logp", r_logp + 0.4))
                rw = self.beta * (c_logp - ref_c)
                rl = self.beta * (r_logp - ref_r)
                loss = round(-self._log_sigmoid(rw - rl), 6)

            margin_val = round(rw - rl, 6)
            metrics.append(
                AlignmentStepMetrics(
                    step=idx,
                    algorithm=self.algorithm,
                    loss=loss,
                    chosen_reward=round(rw, 4),
                    rejected_reward=round(rl, 4),
                    reward_margin=margin_val,
                    reward_accuracy=1.0 if rw > rl else 0.0,
                )
            )
        return metrics
