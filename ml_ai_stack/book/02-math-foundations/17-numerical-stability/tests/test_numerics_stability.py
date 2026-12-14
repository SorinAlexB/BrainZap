import math

import numpy as np
import pytest
import torch
from scipy.special import expit, log_expit, log_softmax as sp_log_softmax, logsumexp as sp_lse

from numerics_stability import (bce_naive, bce_with_logits, digits_lost, log_sigmoid,
                                log_softmax, logsumexp, sigmoid, softmax, softplus,
                                variance_naive, variance_two_pass)
from numerics_stability_solutions import (cross_entropy_from_logits, logdet_cholesky,
                                          naive_quadratic_roots, one_minus_cos,
                                          stable_quadratic_roots, welford_variance)


@pytest.mark.parametrize("scale", [1.0, 100.0, 1e4])
def test_logsumexp_matches_scipy_at_any_scale(scale):
    rng = np.random.default_rng(0)
    for _ in range(20):
        z = rng.normal(size=7) * scale
        assert logsumexp(z) == pytest.approx(sp_lse(z), rel=1e-14)


def test_logsumexp_edge_cases():
    assert logsumexp([1000.0, 1000.0]) == pytest.approx(1000 + math.log(2))
    assert logsumexp([-np.inf, -np.inf]) == -np.inf
    assert logsumexp([5.0]) == 5.0


def test_softmax_and_log_softmax():
    rng = np.random.default_rng(1)
    for scale in [1.0, 1e3]:
        z = rng.normal(size=6) * scale
        p = softmax(z)
        assert p.sum() == pytest.approx(1) and np.all(p >= 0)
        assert np.allclose(p, torch.softmax(torch.tensor(z), 0).numpy())
        assert np.allclose(log_softmax(z), sp_log_softmax(z))
        assert np.allclose(softmax(z + 123.0), p)               # shift invariance


def test_sigmoid_softplus_log_sigmoid():
    z = np.linspace(-1000, 1000, 2001)
    with np.errstate(over="raise"):                             # must never overflow
        s, sp_, ls = sigmoid(z), softplus(z), log_sigmoid(z)
    # atol covers subnormals near z = -710, where expit flushes to 0 and ours keeps e^z
    assert np.allclose(s, expit(z), rtol=1e-13, atol=1e-300)
    assert np.allclose(ls, log_expit(z), rtol=1e-13, atol=0)
    # np.logaddexp(0, z) = log(e^0 + e^z) is NumPy's own stable softplus
    assert np.allclose(sp_, np.logaddexp(0.0, z), rtol=1e-13, atol=0)
    # torch switches to the identity above threshold=20, where log1p(e^-z) < 2.1e-9
    assert np.allclose(sp_, torch.nn.functional.softplus(torch.tensor(z)).numpy(), rtol=1e-9, atol=1e-8)


def test_bce_with_logits_matches_torch_and_naive_where_naive_works():
    rng = np.random.default_rng(2)
    z = rng.normal(size=50) * 3
    y = rng.integers(0, 2, size=50).astype(float)
    ours = bce_with_logits(z, y)
    assert np.allclose(ours, bce_naive(z, y))
    t = torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor(z), torch.tensor(y), reduction="none")
    assert np.allclose(ours, t.numpy())
    big = bce_with_logits(np.array([200.0, -200.0]), np.array([0.0, 1.0]))
    assert np.allclose(big, [200.0, 200.0])


def test_bce_with_logits_gradient_is_sigmoid_minus_y():
    z = torch.tensor([-60.0, -3.0, 0.0, 2.0, 60.0], dtype=torch.float64, requires_grad=True)
    y = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    loss = (torch.nn.functional.softplus(z) - torch.tensor(y) * z).sum()
    loss.backward()
    assert np.allclose(z.grad.numpy(), sigmoid(z.detach().numpy()) - y)


def test_variance_two_pass_vs_naive():
    rng = np.random.default_rng(3)
    x = 1e9 + rng.normal(size=5000)
    assert variance_two_pass(x) == pytest.approx(np.var(x), rel=1e-9)
    assert abs(variance_naive(x) - np.var(x)) > 0.5               # cancellation ruins it


def test_digits_lost_hilbert():
    i = np.arange(6)
    H = 1.0 / (i[:, None] + i[None, :] + 1)
    assert 7 < digits_lost(H) < 8                                 # cond(H_6) is about 1.5e7
    assert digits_lost(np.eye(5)) == pytest.approx(0.0)


def test_exercise1_one_minus_cos():
    x = 1e-8
    assert 1 - math.cos(x) == 0.0
    assert one_minus_cos(x) == pytest.approx(x * x / 2, rel=1e-12)
    for x in [0.1, 1.0, 2.5]:
        assert one_minus_cos(x) == pytest.approx(1 - math.cos(x), rel=1e-12)


def test_exercise2_quadratic_roots():
    big, small = stable_quadratic_roots(1.0, 1e8, 1.0)
    assert small == pytest.approx(-1e-8, rel=1e-12)
    assert big == pytest.approx(-1e8, rel=1e-12)
    naive_small = naive_quadratic_roots(1.0, 1e8, 1.0)[1]
    assert abs(naive_small - (-1e-8)) / 1e-8 > 0.1                # naive loses most digits
    r = stable_quadratic_roots(2.0, -3.0, 1.0)                    # roots 1 and 0.5
    assert sorted(r) == pytest.approx([0.5, 1.0])
    with pytest.raises(ValueError):
        stable_quadratic_roots(1.0, 0.0, 1.0)


def test_exercise3_welford():
    rng = np.random.default_rng(4)
    x = 1e9 + rng.normal(size=3000)
    assert welford_variance(x) == pytest.approx(np.var(x), rel=1e-8)
    assert welford_variance([3.0]) == 0.0
    small = rng.normal(size=100)
    assert welford_variance(small) == pytest.approx(np.var(small), rel=1e-12)


def test_exercise4_cross_entropy_from_logits():
    rng = np.random.default_rng(5)
    Z = rng.normal(size=(8, 5)) * 1e4
    labels = rng.integers(0, 5, size=8)
    ref = torch.nn.functional.cross_entropy(torch.tensor(Z), torch.tensor(labels)).item()
    assert cross_entropy_from_logits(Z, labels) == pytest.approx(ref, rel=1e-12)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        P = np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True)
        naive = -np.mean(np.log(P[np.arange(8), labels]))
    assert not np.isfinite(naive)


def test_exercise5_logdet():
    A = 10.0 * np.eye(400)
    with np.errstate(over="ignore", divide="ignore"):
        assert np.log(np.linalg.det(A)) == np.inf
    assert logdet_cholesky(A) == pytest.approx(400 * math.log(10))
    rng = np.random.default_rng(6)
    M = rng.normal(size=(30, 30))
    S = M @ M.T + 30 * np.eye(30)
    assert logdet_cholesky(S) == pytest.approx(np.linalg.slogdet(S)[1])
