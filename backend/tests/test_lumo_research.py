import math
import pytest

from app.research.architecture import (
    GroupedQueryAttention,
    LumoRMSNorm,
    LumoSwiGLUMLP,
    LumoTransformerConfig,
    RotaryPositionEmbedding,
)
from app.research.evaluator import LumoBenchmarkEvaluator
from app.research.trainer import LumoAlignmentTrainer, QLoRATrainingConfig

def test_lumo_transformer_config_and_gqa_ratio():
    cfg = LumoTransformerConfig(
        hidden_size=4096,
        intermediate_size=14336,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
    )
    assert cfg.head_dim == 128
    assert cfg.num_key_value_groups == 4

    breakdown = cfg.estimate_parameter_breakdown()
    # 7B class model has > 7 billion parameters
    assert breakdown["total_parameters"] > 7_000_000_000

def test_rmsnorm_and_rope_norm_preservation():
    norm = LumoRMSNorm(dim=4, eps=1e-6)
    out = norm.forward_vector([2.0, -2.0, 2.0, -2.0])
    mean_sq = sum(x * x for x in out) / 4.0
    assert abs(mean_sq - 1.0) < 1e-4

    # RoPE is an orthogonal rotation and must preserve Euclidean norm
    rope = RotaryPositionEmbedding(head_dim=8)
    vec = [1.0, 0.5, -0.5, 2.0, 0.25, -1.5, 0.75, -0.25]
    rotated = rope.apply_rotary_pos_emb(vec, position_idx=42)
    orig_norm = math.sqrt(sum(x * x for x in vec))
    rot_norm = math.sqrt(sum(x * x for x in rotated))
    assert abs(orig_norm - rot_norm) < 1e-6

def test_gqa_kv_head_broadcasting_and_swiglu():
    cfg = LumoTransformerConfig(num_attention_heads=8, num_key_value_heads=2, hidden_size=64)
    gqa = GroupedQueryAttention(cfg)
    kv_heads = [[1.0, 2.0], [3.0, 4.0]]
    expanded = gqa.repeat_kv_heads(kv_heads)
    assert len(expanded) == 8
    assert expanded[0] == [1.0, 2.0] and expanded[3] == [1.0, 2.0]
    assert expanded[4] == [3.0, 4.0] and expanded[7] == [3.0, 4.0]

    swiglu_out = LumoSwiGLUMLP.forward_elementwise([0.0, 2.0], [5.0, 3.0])
    assert swiglu_out[0] == 0.0
    assert swiglu_out[1] > 5.0

def test_qlora_dpo_trainer_and_benchmark_evaluator():
    cfg = LumoTransformerConfig()
    qlora = QLoRATrainingConfig(lora_r=16, lora_alpha=32, dpo_beta=0.1)
    trainer = LumoAlignmentTrainer(cfg, qlora)

    summary = trainer.compute_trainable_summary()
    assert 0.1 < float(summary["trainable_percentage"]) < 2.0
    assert float(summary["estimated_vram_gb"]) < 12.0

    curve = trainer.simulate_alignment_curve(num_steps=10)
    assert curve[-1]["dpo_loss"] < curve[0]["dpo_loss"]
    assert curve[-1]["reward_margin"] > curve[0]["reward_margin"]

    ppl = LumoBenchmarkEvaluator.compute_perplexity([1.5, 1.7, 1.6])
    assert abs(ppl - math.exp(1.6)) < 1e-3

    pass_at_1 = LumoBenchmarkEvaluator.compute_pass_at_k(n=10, c=8, k=1)
    assert pass_at_1 == 0.8
