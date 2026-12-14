import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.special import logsumexp as sp_logsumexp
from scipy.special import softmax as sp_softmax

from fp_bits import (BFLOAT16, FLOAT16, FLOAT32, FLOAT64, FORMATS, bits_to_float,
                     float_to_bits, kahan_sum, logsumexp, logsumexp_naive, machine_epsilon,
                     one_minus_cos_naive, one_minus_cos_stable, round_to, softmax, split_bits)
from fp_solutions import (bce_naive, bce_with_logits, log_sigmoid, next_up,
                          quadratic_roots, quadratic_roots_naive, ulp, welford_var)

RNG = np.random.default_rng(0)
VALUES = np.concatenate([RNG.normal(0, 1, 300), RNG.normal(0, 1e5, 300), RNG.normal(0, 1e-6, 300),
                         [0.0, -0.0, 1.0, -1.0, 65504.0, 65520.0, 1e-8, 3e38, 1e-45]])


def test_float64_round_trip():
    for v in VALUES:
        assert bits_to_float(float_to_bits(v, FLOAT64), FLOAT64) == v


@pytest.mark.parametrize("fmt,np_type", [(FLOAT32, np.float32), (FLOAT16, np.float16)])
def test_numpy_formats(fmt, np_type):
    with np.errstate(over="ignore"):
        for v in VALUES:
            assert round_to(v, fmt) == float(np_type(v))


def test_bfloat16_matches_torch():
    for v in VALUES:
        ref = float(torch.tensor(float(v), dtype=torch.float32).to(torch.bfloat16))
        assert round_to(v, BFLOAT16) == ref
    assert math.isnan(round_to(math.nan, BFLOAT16))


def test_special_values():
    for fmt in FORMATS.values():
        assert round_to(math.inf, fmt) == math.inf
        assert round_to(-math.inf, fmt) == -math.inf
        assert math.isnan(round_to(math.nan, fmt))
        assert math.copysign(1, round_to(-0.0, fmt)) == -1
        sign, exp, frac = split_bits(float_to_bits(1.0, fmt), fmt)
        assert (sign, exp, frac) == (0, fmt.bias, 0)


def test_format_constants_match_finfo():
    for name, dt in [("float64", np.float64), ("float32", np.float32), ("float16", np.float16)]:
        info, f = np.finfo(dt), FORMATS[name]
        assert f.epsilon == info.eps and f.max_value == info.max and f.min_normal == info.smallest_normal
    bf = torch.finfo(torch.bfloat16)
    assert BFLOAT16.epsilon == bf.eps and BFLOAT16.max_value == bf.max and BFLOAT16.min_normal == bf.tiny
    assert machine_epsilon() == np.finfo(np.float64).eps


def test_cancellation():
    assert one_minus_cos_naive(1e-8) == 0.0
    for x in [1e-1, 1e-3, 1e-5, 1e-8, 1e-12]:
        true = 0.5 - x**2 / 24 + x**4 / 720 - x**6 / 40320 + x**8 / 3628800
        assert one_minus_cos_stable(x) == pytest.approx(true, rel=1e-14)


def test_kahan_sum():
    xs = [0.1] * 1000 + [1e16, 1.0, -1e16] * 10
    assert kahan_sum([0.1] * 10) == 1.0
    rng = np.random.default_rng(3)
    ys = (rng.normal(0, 1, 100_000) * 10.0 ** rng.integers(-8, 8, 100_000)).tolist()
    exact = math.fsum(ys)
    naive = 0.0
    for y in ys:
        naive += y
    assert abs(kahan_sum(ys) - exact) <= abs(naive - exact)
    assert math.isfinite(kahan_sum(xs))


def test_logsumexp_and_softmax():
    rng = np.random.default_rng(4)
    for scale in [1, 100, 1000]:
        z = rng.normal(0, scale, 50)
        assert logsumexp(z.tolist()) == pytest.approx(sp_logsumexp(z), rel=1e-12)
        np.testing.assert_allclose(softmax(z.tolist()), sp_softmax(z), rtol=1e-10, atol=1e-300)
        assert sum(softmax(z.tolist())) == pytest.approx(1.0)
    with pytest.raises(OverflowError):
        logsumexp_naive([1000.0])
    assert logsumexp([-math.inf, -math.inf]) == -math.inf


def test_next_up_and_ulp():
    for x in [1.0, 0.1, 1e16, 3.5e-300, 1e300, 5e-324]:
        assert next_up(x) == math.nextafter(x, math.inf)
        assert ulp(x) == math.ulp(x)
    assert ulp(1.0) == 2.0**-52 and ulp(1e16) == 2.0
    with pytest.raises(ValueError):
        next_up(-1.0)


def test_quadratic_roots():
    small, big = quadratic_roots(1.0, 1e8, 1.0)
    assert small == pytest.approx(-1e8, rel=1e-15)
    assert big == pytest.approx(-1e-8, rel=1e-15)
    naive_root = quadratic_roots_naive(1.0, 1e8, 1.0)[0]
    assert abs(naive_root - -1e-8) / 1e-8 > 0.1           # the naive root is badly wrong
    rng = np.random.default_rng(5)
    for _ in range(200):
        r1, r2 = sorted(rng.normal(0, 10, 2))
        a = rng.uniform(0.5, 2)
        ours = quadratic_roots(a, -a * (r1 + r2), a * r1 * r2)
        np.testing.assert_allclose(ours, [r1, r2], rtol=1e-6, atol=1e-9)


def test_welford():
    rng = np.random.default_rng(6)
    x = 1e8 + rng.normal(0, 1, 20_000)
    assert welford_var(x.tolist()) == pytest.approx(np.var(x), rel=1e-6)
    one_pass = np.mean(x**2) - np.mean(x) ** 2
    assert abs(one_pass - np.var(x)) > 0.1
    assert welford_var([5.0]) == 0.0
    with pytest.raises(ValueError):
        welford_var([])


def test_bce_with_logits():
    for z in [-800.0, -30.0, -1.0, 0.0, 0.5, 30.0, 800.0]:
        for y in [0.0, 1.0, 0.3]:
            ref = F.binary_cross_entropy_with_logits(torch.tensor(z, dtype=torch.float64),
                                                     torch.tensor(y, dtype=torch.float64)).item()
            # torch's formula loses a few digits on losses near 1e-13, so allow an absolute 1e-12
            assert bce_with_logits(z, y) == pytest.approx(ref, rel=1e-12, abs=1e-12)
    assert bce_with_logits(-30.0, 0.0) == pytest.approx(math.exp(-30), rel=1e-12)
    assert log_sigmoid(0.0) == pytest.approx(math.log(0.5))
    assert not math.isfinite(bce_naive(800.0, 0.0))
    assert math.isnan(bce_naive(800.0, 1.0))
