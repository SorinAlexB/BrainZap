import math

import pytest
import torch

from infer_opt import CachedGPT, GPTConfig
from ternary_quant import (BITS_PER_TERNARY_WEIGHT, ste, ternarize_model, ternary_dequantize, ternary_qat,
                           ternary_quantize)


def test_values_lie_in_minus_one_zero_one_times_scale():
    w = torch.randn(40, 30, generator=torch.Generator().manual_seed(0))
    codes, gamma = ternary_quantize(w)
    assert set(codes.unique().tolist()) <= {-1.0, 0.0, 1.0}
    assert gamma.item() == pytest.approx(w.abs().mean().item())
    assert set(ternary_dequantize(w).unique().tolist()) <= {-gamma.item(), 0.0, gamma.item()}


def test_hand_case():
    w = torch.tensor([[0.9, -0.1, 0.0, -1.1]])        # mean |w| = 0.525
    codes, gamma = ternary_quantize(w)
    assert codes.tolist() == [[1.0, 0.0, 0.0, -1.0]] and gamma.item() == pytest.approx(0.525)


def test_bits_per_weight():
    assert BITS_PER_TERNARY_WEIGHT == pytest.approx(math.log2(3)) and 1.58 < BITS_PER_TERNARY_WEIGHT < 1.59


def test_ste_forward_is_ternary_and_gradient_is_identity():
    w = torch.randn(5, 6, requires_grad=True)
    out = ste(w)
    assert torch.allclose(out.detach(), ternary_dequantize(w.detach()), atol=1e-6)
    out.sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))


def make():
    torch.manual_seed(0)
    return CachedGPT(GPTConfig(vocab_size=20, context_length=16, d_model=16, n_heads=2, n_layers=2))


def test_ternarize_model_touches_only_block_matrices():
    m = make()
    q, zero_frac = ternarize_model(m)
    assert 0.0 < zero_frac < 1.0
    assert torch.equal(q.tok_emb.weight, m.tok_emb.weight)
    w = q.blocks[0].attn.W_q.weight
    assert len(w.unique()) <= 3 and not torch.equal(w, m.blocks[0].attn.W_q.weight)


def test_qat_runs_and_returns_ternary_blocks():
    m = make()
    data = torch.randint(0, 20, (500,), generator=torch.Generator().manual_seed(1))
    q = ternary_qat(m, data, steps=3)
    assert len(q.blocks[1].ff[0].weight.unique()) <= 3
