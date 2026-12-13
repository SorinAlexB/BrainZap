import math

import pytest
import torch

from lowprec_formats import (E4M3, E5M2, FORMATS, TF32, emulated_matmul, quantize, round_mantissa, roundtrip_with_torch,
                             scaled_quantize)


def test_largest_values_follow_the_layouts():
    assert E5M2.max_finite == 57344.0 == (2 - 2 ** -2) * 2 ** 15            # top exponent code reserved for inf and NaN
    assert E4M3.max_finite == 448.0 == (2 - 2 ** -2) * 2 ** 8               # only one NaN pattern, so one more binade is usable
    assert TF32.max_finite == pytest.approx(3.4e38, rel=0.01)
    assert (E4M3.exp_bits + E4M3.man_bits + 1, E5M2.exp_bits + E5M2.man_bits + 1) == (8, 8)


def test_epsilon_and_unit_roundoff_formulas():
    for f in FORMATS.values():
        assert f.eps == 2.0 ** -f.man_bits and f.unit_roundoff == f.eps / 2 and f.precision == f.man_bits + 1
    assert E4M3.eps == 0.125 and E5M2.eps == 0.25 and TF32.eps == 2 ** -10
    assert E4M3.min_normal == 2 ** -6 and E4M3.min_subnormal == 2 ** -9
    assert E5M2.min_normal == 2 ** -14 and E5M2.min_subnormal == 2 ** -16


def test_formats_match_torch_when_available():
    x = torch.exp(torch.empty(20000).uniform_(math.log(1e-6), math.log(1e3), generator=torch.Generator().manual_seed(0))) * torch.sign(torch.randn(20000))
    for f in (E4M3, E5M2):
        ref = roundtrip_with_torch(x, f)
        if ref is None:
            pytest.skip("this PyTorch has no float8 dtypes")
        assert torch.equal(quantize(x, f), ref)


def test_bit_masking_equals_explicit_rounding_in_range():
    x = torch.exp(torch.empty(20000).uniform_(math.log(1e-3), math.log(1e3), generator=torch.Generator().manual_seed(1)))
    assert torch.equal(round_mantissa(x, 10), quantize(x, TF32))
    assert torch.equal(round_mantissa(x, 7), x.to(torch.bfloat16).to(torch.float32))
    assert torch.equal(round_mantissa(x, 2), quantize(x, E5M2))


def test_worst_relative_error_is_bounded_by_unit_roundoff_in_the_normal_range():
    g = torch.Generator().manual_seed(2)
    for f, lo, hi in [(E4M3, 0.02, 400.0), (E5M2, 1e-4, 5e4), (TF32, 1e-3, 1e6)]:
        x = torch.exp(torch.empty(50000).uniform_(math.log(lo), math.log(hi), generator=g))
        err = ((quantize(x, f) - x).abs() / x).max().item()
        assert err <= f.unit_roundoff * 1.001 and err > 0.8 * f.unit_roundoff


def test_saturation_and_underflow():
    assert quantize(torch.tensor([1e6, -1e6]), E4M3).tolist() == [448.0, -448.0]
    assert quantize(torch.tensor([1e-4]), E4M3).item() == 0.0
    assert quantize(torch.tensor([2 ** -9]), E4M3).item() == 2 ** -9


def test_matmul_error_orders_the_formats_and_scaling_rescues_small_tensors():
    g = torch.Generator().manual_seed(3)
    a, b = torch.randn(128, 128, generator=g), torch.randn(128, 128, generator=g)
    ref = a @ b
    err = {k: ((emulated_matmul(a, b, k) - ref).norm() / ref.norm()).item() for k in ("fp16", "bf16", TF32, E5M2, E4M3)}
    assert err["fp16"] == pytest.approx(err[TF32], rel=0.01)       # same 10 stored mantissa bits
    assert err[TF32] < err["bf16"] < err[E4M3] < err[E5M2]
    small = torch.randn(5000, generator=g) * 1e-4
    plain = (quantize(small, E4M3) - small).norm() / small.norm()
    scaled = (scaled_quantize(small, E4M3)[0] - small).norm() / small.norm()
    assert plain > 0.9 and scaled < 0.05
