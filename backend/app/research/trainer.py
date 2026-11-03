from dataclasses import dataclass, field
import math
from typing import Dict, List, Tuple

from app.research.architecture import LumoTransformerConfig


@dataclass
class QLoRATrainingConfig:
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    quantization_bits: int = 4
    learning_rate: float = 2e-4
    dpo_beta: float = 0.1
    max_steps: int = 100

    @property
    def scaling_factor(self) -> float:
        return self.lora_alpha / float(self.lora_r)


class LoRALinearAdapter:
    def __init__(self, in_features: int, out_features: int, r: int = 16, alpha: int = 32):
        if r <= 0:
            raise ValueError("LoRA rank r must be positive.")
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / float(r)

    @property
    def base_parameters(self) -> int:
        return self.in_features * self.out_features

    @property
    def trainable_lora_parameters(self) -> int:
        return (self.in_features * self.r) + (self.r * self.out_features)


class LumoAlignmentTrainer:
    def __init__(self, model_config: LumoTransformerConfig, qlora_config: QLoRATrainingConfig):
        self.model_config = model_config
        self.qlora_config = qlora_config

    def compute_trainable_summary(self) -> Dict[str, float | int]:
        base_breakdown = self.model_config.estimate_parameter_breakdown()
        total_base = base_breakdown["total_parameters"]

        h = self.model_config.hidden_size
        kv = self.model_config.num_key_value_heads * self.model_config.head_dim
        inter = self.model_config.intermediate_size
        r = self.qlora_config.lora_r

        per_layer_lora = 0
        shapes = {
            "q_proj": (h, h),
            "k_proj": (h, kv),
            "v_proj": (h, kv),
            "o_proj": (h, h),
            "gate_proj": (h, inter),
            "up_proj": (h, inter),
            "down_proj": (inter, h),
        }
        for mod_name in self.qlora_config.target_modules:
            if mod_name in shapes:
                in_d, out_d = shapes[mod_name]
                per_layer_lora += (in_d * r) + (r * out_d)

        total_trainable = per_layer_lora * self.model_config.num_hidden_layers
        pct = round((total_trainable / max(1, total_base)) * 100.0, 4)
        vram_gb = round(((total_base * 0.55) + (total_trainable * 4.0)) / (1024**3), 2)

        return {
            "base_parameters": total_base,
            "trainable_lora_parameters": total_trainable,
            "trainable_percentage": pct,
            "quantization_bits": self.qlora_config.quantization_bits,
            "estimated_vram_gb": vram_gb,
        }

    @staticmethod
    def compute_dpo_step_loss(
        policy_chosen_logp: float,
        policy_rejected_logp: float,
        ref_chosen_logp: float,
        ref_rejected_logp: float,
        beta: float = 0.1,
    ) -> Tuple[float, float]:
        chosen_logratios = policy_chosen_logp - ref_chosen_logp
        rejected_logratios = policy_rejected_logp - ref_rejected_logp
        logits = beta * (chosen_logratios - rejected_logratios)

        if logits >= 0:
            loss = math.log(1.0 + math.exp(-logits))
        else:
            loss = -logits + math.log(1.0 + math.exp(logits))

        reward_margin = beta * (chosen_logratios - rejected_logratios)
        return round(loss, 6), round(reward_margin, 6)

    def simulate_alignment_curve(self, num_steps: int = 20) -> List[Dict[str, float | int]]:
        history: List[Dict[str, float | int]] = []
        for step in range(1, num_steps + 1):
            progress = step / float(num_steps)
            policy_chosen = -1.2 + (0.65 * progress)
            policy_rejected = -1.4 - (0.55 * progress)
            loss, margin = self.compute_dpo_step_loss(
                policy_chosen_logp=policy_chosen,
                policy_rejected_logp=policy_rejected,
                ref_chosen_logp=-1.25,
                ref_rejected_logp=-1.35,
                beta=self.qlora_config.dpo_beta,
            )
            history.append(
                {
                    "step": step,
                    "dpo_loss": loss,
                    "reward_margin": margin,
                    "learning_rate": round(
                        self.qlora_config.learning_rate * (1.0 - 0.5 * progress), 7
                    ),
                }
            )
        return history
