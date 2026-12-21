"""Attention, RoPE, causal masking, padding, document packing, and KV-cache tests."""

from __future__ import annotations

import torch

from lumo_foundation.model import (
    LumoProForCausalLM,
    RotaryEmbedding,
    apply_rotary_pos_emb,
    get_preset_config,
)


def test_rope_dimensions_and_norm_preservation() -> None:
    rope = RotaryEmbedding(head_dim=32, max_position_embeddings=64, theta=10000.0)
    pos = torch.arange(16).unsqueeze(0).expand(2, 16)
    cos, sin = rope(pos, dtype=torch.float32)
    assert cos.shape == (2, 1, 16, 32)
    assert sin.shape == (2, 1, 16, 32)

    q = torch.randn(2, 4, 16, 32)
    k = torch.randn(2, 2, 16, 32)
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape
    # Orthogonal rotation preserves L2 norm
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k.norm(dim=-1), k_rot.norm(dim=-1), atol=1e-5)


def test_causal_mask_prevents_future_token_leakage() -> None:
    torch.manual_seed(123)
    cfg = get_preset_config("tiny-cpu")
    model = LumoProForCausalLM(cfg).eval()

    x1 = torch.randint(1, cfg.vocab_size, (1, 16))
    x2 = x1.clone()
    x2[0, 8:] = (x2[0, 8:] + 13) % cfg.vocab_size  # Perturb future tokens [8..15]

    with torch.no_grad():
        logits1 = model(x1).logits
        logits2 = model(x2).logits

    # Positions [0..7] MUST be bit-for-bit / numerically identical despite future changes
    assert torch.allclose(logits1[:, :8, :], logits2[:, :8, :], atol=1e-5)
    # Position 8+ MUST differ
    assert not torch.allclose(logits1[:, 8:, :], logits2[:, 8:, :], atol=1e-4)


def test_padding_mask_isolation_and_finite_backward() -> None:
    torch.manual_seed(99)
    cfg = get_preset_config("tiny-cpu")
    model = LumoProForCausalLM(cfg)

    # Sequence with left-padding (triggers all-masked query edge case if handled poorly)
    input_ids = torch.randint(1, cfg.vocab_size, (2, 12))
    attention_mask = torch.tensor(
        [
            [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100

    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )

    # Changing padded token IDs must not change logits at unpadded positions
    model.eval()
    perturbed = input_ids.clone()
    perturbed[attention_mask == 0] = (perturbed[attention_mask == 0] + 7) % cfg.vocab_size
    with torch.no_grad():
        l1 = model(input_ids, attention_mask=attention_mask).logits
        l2 = model(perturbed, attention_mask=attention_mask).logits
    assert torch.allclose(l1[0, 3:], l2[0, 3:], atol=1e-5)
    assert torch.allclose(l1[1, :8], l2[1, :8], atol=1e-5)


def test_document_boundary_isolation() -> None:
    torch.manual_seed(55)
    cfg = get_preset_config("tiny-cpu")
    model = LumoProForCausalLM(cfg).eval()

    # Two packed documents in one sequence: doc 0 = [0..5], doc 1 = [6..11]
    x1 = torch.randint(1, cfg.vocab_size, (1, 12))
    x2 = x1.clone()
    x2[0, :6] = (x2[0, :6] + 19) % cfg.vocab_size  # Change doc 0 completely
    doc_ids = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)

    with torch.no_grad():
        l1 = model(x1, document_ids=doc_ids).logits
        l2 = model(x2, document_ids=doc_ids).logits

    # Doc 1 tokens MUST be completely invariant to changes in Doc 0
    assert torch.allclose(l1[:, 6:, :], l2[:, 6:, :], atol=1e-5)


def test_kv_cache_matches_full_forward() -> None:
    torch.manual_seed(2026)
    cfg = get_preset_config("tiny-cpu")
    model = LumoProForCausalLM(cfg).eval()

    tokens = torch.randint(1, cfg.vocab_size, (1, 10))
    with torch.no_grad():
        full_logits = model(tokens).logits

        # Prefill 6 tokens, then decode remaining 4 tokens one-by-one with KV cache
        prefill = model(tokens[:, :6], use_cache=True)
        past = prefill.past_key_values
        step_logits = [prefill.logits]
        for t in range(6, 10):
            step = model(tokens[:, t : t + 1], past_key_values=past, use_cache=True)
            past = step.past_key_values
            step_logits.append(step.logits)
        cached_logits = torch.cat(step_logits, dim=1)

    assert torch.allclose(full_logits, cached_logits, atol=1e-5)
