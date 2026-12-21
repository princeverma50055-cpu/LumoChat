"""Architecture tests for LUMO Pro foundation model."""

from __future__ import annotations

import pytest
import torch

from lumo_foundation.model import (
    LumoProConfig,
    LumoProForCausalLM,
    LumoSwiGLUMLP,
    RMSNorm,
    get_preset_config,
)


def test_config_validation_and_presets() -> None:
    cfg_50m = get_preset_config("50m")
    assert cfg_50m.estimate_parameter_count() == 52_179_456

    cfg_100m = get_preset_config("100m")
    assert cfg_100m.estimate_parameter_count() == 100_682_496

    cfg_500m = get_preset_config("500m")
    assert cfg_500m.estimate_parameter_count() == 502_073_600

    with pytest.raises(ValueError, match="divisible"):
        LumoProConfig(hidden_size=128, num_attention_heads=8, num_key_value_heads=3)

    with pytest.raises(ValueError, match="even integer"):
        LumoProConfig(hidden_size=120, num_attention_heads=4, num_key_value_heads=2, head_dim=15)


def test_parameter_report_matches_analytical() -> None:
    cfg = get_preset_config("tiny-cpu")
    model = LumoProForCausalLM(cfg)
    report = model.get_parameter_report()

    assert report.matches_analytical_estimate is True
    assert report.total_parameters == 918_144
    assert report.tie_word_embeddings is True
    assert report.lm_head_parameters == 0
    assert model.lm_head.weight.data_ptr() == model.embed_tokens.weight.data_ptr()


def test_rmsnorm_finite_and_scale() -> None:
    norm = RMSNorm(hidden_size=64, eps=1e-6)
    x = torch.randn(2, 16, 64) * 50.0
    y = norm(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


def test_swiglu_dimensions_and_gradients() -> None:
    cfg = get_preset_config("tiny-cpu")
    mlp = LumoSwiGLUMLP(cfg)
    x = torch.randn(2, 12, cfg.hidden_size, requires_grad=True)
    y = mlp(x)
    assert y.shape == (2, 12, cfg.hidden_size)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert mlp.gate_proj.weight.grad is not None and mlp.gate_proj.weight.grad.abs().sum() > 0


def test_random_initialization_and_determinism() -> None:
    cfg = get_preset_config("tiny-cpu")
    torch.manual_seed(42)
    m1 = LumoProForCausalLM(cfg)
    torch.manual_seed(42)
    m2 = LumoProForCausalLM(cfg)

    info = m1.verify_initialization()
    assert info["verified"] is True
    assert info["min_weight_std"] > 0.0

    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.equal(p1, p2)


def test_forward_backward_and_gradient_checkpointing() -> None:
    torch.manual_seed(7)
    cfg = get_preset_config("tiny-cpu")
    model = LumoProForCausalLM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 32))
    labels = input_ids.clone()
    labels[:, :4] = -100  # Verify masked labels are ignored cleanly

    out = model(input_ids=input_ids, labels=labels)
    assert out.logits.shape == (2, 32, cfg.vocab_size)
    assert out.loss is not None
    assert torch.isfinite(out.loss)

    out.loss.backward()
    grad_norms = [
        p.grad.detach().norm().item()
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grad_norms) == sum(1 for p in model.parameters() if p.requires_grad)
    assert all(g > 0.0 for g in grad_norms)

    # Verify gradient checkpointing produces identical loss and finite grads
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable()
    out_ckpt = model(input_ids=input_ids, labels=labels)
    assert out_ckpt.loss is not None
    assert torch.allclose(out.loss.detach(), out_ckpt.loss.detach(), atol=1e-5)
    out_ckpt.loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
