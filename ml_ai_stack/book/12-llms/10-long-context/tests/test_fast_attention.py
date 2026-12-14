import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from fast_attention import (flops_linear, flops_softmax, linear_attention, linear_attention_recurrent,  # noqa: E402
                            make_linear_gpt, softmax_attention, tiled_attention)
from long_context import RopeConfig  # noqa: E402


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("block", [1, 7, 16, 64, 100])
def test_tiled_equals_sdpa(causal, block):
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 50, 8, dtype=torch.float64) for _ in range(3))
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
    assert torch.allclose(tiled_attention(q, k, v, block, causal), ref, atol=1e-6)


def test_tiled_float32_and_large_scores():
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, 40, 16) * 8 for _ in range(3))            # big scores would overflow a naive exp
    out = tiled_attention(q, k, v, 8)
    # Reference in float64, so the test does not depend on which float32 SDPA kernel the machine has.
    # Scores this large make softmax sensitive to float32 rounding: over 200 seeds both our kernel and
    # PyTorch's own float32 SDPA land up to ~2.3e-4 from float64, so 1e-3 is the float32 tolerance.
    ref = torch.nn.functional.scaled_dot_product_attention(q.double(), k.double(), v.double())
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    assert torch.allclose(out.double(), ref, atol=1e-3)


def test_tiled_never_forms_full_matrix():
    q = k = v = torch.randn(1, 64, 4)
    _, peak = tiled_attention(q, k, v, block=8, return_stats=True)
    assert peak == 64 * 8 < 64 * 64


def test_linear_recurrence_equals_parallel():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 2, 30, 6, dtype=torch.float64) for _ in range(3))
    par = linear_attention(q, k, v, causal=True)
    rec = linear_attention_recurrent(q, k, v)
    assert torch.allclose(par, rec, atol=1e-10)


def test_linear_noncausal_matches_explicit_weights():
    torch.manual_seed(0)
    q, k, v = (torch.randn(12, 5, dtype=torch.float64) for _ in range(3))
    from fast_attention import elu_feature
    w = elu_feature(q) @ elu_feature(k).T
    ref = (w / w.sum(-1, keepdim=True)) @ v
    assert torch.allclose(linear_attention(q, k, v), ref, atol=1e-8)


def test_linear_causal_ignores_future():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 20, 4) for _ in range(3))
    a = linear_attention_recurrent(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[:, 10:] += 5
    v2[:, 10:] += 5
    b = linear_attention_recurrent(q, k2, v2)
    assert torch.allclose(a[:, :10], b[:, :10])


def test_linear_is_not_softmax():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 20, 4) for _ in range(3))
    assert not torch.allclose(linear_attention(q, k, v, causal=True), softmax_attention(q, k, v), atol=1e-2)


def test_flops_crossover():
    assert flops_linear(10_000, 64) < flops_softmax(10_000, 64)
    assert flops_linear(32, 64) > flops_softmax(32, 64)


def test_linear_gpt_runs_and_is_causal():
    torch.manual_seed(0)
    m = make_linear_gpt(RopeConfig(20, d_model=16, n_heads=2, n_layers=2))
    x = torch.randint(0, 20, (2, 12))
    a, _ = m(x)
    x2 = x.clone()
    x2[:, 8:] = (x2[:, 8:] + 1) % 20
    b, _ = m(x2)
    assert torch.allclose(a[:, :8], b[:, :8], atol=1e-5)
