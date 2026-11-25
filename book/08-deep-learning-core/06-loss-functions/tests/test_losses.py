import numpy as np
import pytest
import torch
import torch.nn.functional as F

from losses_scratch import (bce_from_probs, bce_naive, bce_with_logits, bce_with_logits_grad, best_constant,
                            cross_entropy, cross_entropy_grad, entropy, gaussian_nll, huber, kl_divergence,
                            log_sigmoid, log_softmax, mae, mse, nll)
from losses_solutions import (double_softmax_floor, fit_heteroscedastic, focal_loss, grid_best_constant,
                              smooth_l1, smooth_l1_via_huber)

torch.set_num_threads(1)
RNG = np.random.default_rng(0)
T = torch.tensor


def test_regression_losses_match_torch():
    p, t = RNG.normal(size=40) * 2, RNG.normal(size=40) * 2
    assert mse(p, t) == pytest.approx(F.mse_loss(T(p), T(t)).item(), abs=1e-12)
    assert mae(p, t) == pytest.approx(F.l1_loss(T(p), T(t)).item(), abs=1e-12)
    for d in (0.3, 1.0, 4.0):
        assert huber(p, t, d) == pytest.approx(F.huber_loss(T(p), T(t), delta=d).item(), abs=1e-12)


def test_bce_variants():
    z, y = RNG.normal(size=30) * 6, RNG.integers(0, 2, 30).astype(float)
    ref = F.binary_cross_entropy_with_logits(T(z), T(y)).item()
    assert bce_with_logits(z, y) == pytest.approx(ref, abs=1e-12)
    assert bce_from_probs(1 / (1 + np.exp(-z)), y) == pytest.approx(ref, abs=1e-9)
    assert bce_naive(np.array([50.0]), np.array([0.0])) == np.inf
    assert bce_with_logits(np.array([50.0]), np.array([0.0])) == pytest.approx(50.0)
    zt = T(z, requires_grad=True)
    F.binary_cross_entropy_with_logits(zt, T(y)).backward()
    np.testing.assert_allclose(bce_with_logits_grad(z, y), zt.grad.numpy(), atol=1e-15)


def test_log_sigmoid_extremes():
    z = np.array([-1000.0, -30.0, 0.0, 30.0, 1000.0])
    np.testing.assert_allclose(log_sigmoid(z), F.logsigmoid(T(z)).numpy(), atol=1e-12)


@pytest.mark.parametrize("eps", [0.0, 0.05, 0.3])
def test_cross_entropy_and_grad(eps):
    Z, y = RNG.normal(size=(20, 6)) * 4, RNG.integers(0, 6, 20)
    Zt = T(Z, requires_grad=True)
    loss = F.cross_entropy(Zt, T(y), label_smoothing=eps)
    loss.backward()
    assert cross_entropy(Z, y, eps) == pytest.approx(loss.item(), abs=1e-12)
    np.testing.assert_allclose(cross_entropy_grad(Z, y, eps), Zt.grad.numpy(), atol=1e-15)
    assert nll(log_softmax(Z), y) == pytest.approx(F.cross_entropy(T(Z), T(y)).item(), abs=1e-12)


def test_log_softmax_stable():
    out = log_softmax(np.array([[1000.0, 0.0, -1000.0]]))
    assert np.isfinite(out[0, :2]).all() and out[0, 0] == pytest.approx(0.0)


def test_entropy_kl_identity_and_torch():
    P = np.exp(log_softmax(RNG.normal(size=(10, 5))))
    Q = np.exp(log_softmax(RNG.normal(size=(10, 5))))
    ce = -(P * np.log(Q)).sum(axis=1)
    np.testing.assert_allclose(ce, entropy(P) + kl_divergence(P, Q), atol=1e-12)
    ref = F.kl_div(T(np.log(Q)), T(P), reduction="batchmean").item()
    assert kl_divergence(P, Q).mean() == pytest.approx(ref, abs=1e-12)
    assert (kl_divergence(P, Q) >= 0).all() and np.allclose(kl_divergence(P, P), 0)
    assert entropy(np.array([[1.0, 0.0]]))[0] == 0.0


def test_gaussian_nll():
    mu, t, var = RNG.normal(size=25), RNG.normal(size=25), RNG.uniform(0.2, 3, 25)
    ref = F.gaussian_nll_loss(T(mu), T(t), T(var), full=True).item()
    assert gaussian_nll(mu, var, t) == pytest.approx(ref, abs=1e-12)


def test_best_constant():
    y = RNG.exponential(size=301)
    assert best_constant(y, "mse") == pytest.approx(y.mean())
    assert best_constant(y, "mae") == pytest.approx(np.median(y))
    c = best_constant(y, "huber", delta=0.5)
    grid = np.linspace(c - 0.01, c + 0.01, 201)
    assert abs(grid_best_constant(y, lambda p, t: huber(p, t, 0.5), grid) - c) < 2e-4
    with pytest.raises(ValueError):
        best_constant(y, "hinge")


def test_grid_best_constant():
    y = RNG.exponential(size=101)
    grid = np.linspace(0, 3, 30001)
    assert grid_best_constant(y, mse, grid) == pytest.approx(y.mean(), abs=1e-4)
    assert grid_best_constant(y, mae, grid) == pytest.approx(np.median(y), abs=1e-4)


def test_smooth_l1():
    p, t = RNG.normal(size=40) * 3, RNG.normal(size=40)
    for beta in (0.5, 1.0, 2.0):
        ref = F.smooth_l1_loss(T(p), T(t), beta=beta).item()
        assert smooth_l1(p, t, beta) == pytest.approx(ref, abs=1e-12)
        assert smooth_l1_via_huber(p, t, beta) == pytest.approx(ref, abs=1e-12)


def test_double_softmax_floor():
    K = 10
    assert double_softmax_floor(K) == pytest.approx(1.4612, abs=1e-4)
    z = torch.zeros(1, K, requires_grad=True)
    opt = torch.optim.SGD([z], lr=50.0)
    for _ in range(3000):
        opt.zero_grad()
        F.cross_entropy(torch.softmax(z, 1), torch.tensor([0])).backward()
        opt.step()
    loss = F.cross_entropy(torch.softmax(z, 1), torch.tensor([0])).item()
    assert double_softmax_floor(K) <= loss < double_softmax_floor(K) + 0.01


def test_focal_loss():
    z, y = RNG.normal(size=30) * 3, RNG.integers(0, 2, 30).astype(float)
    assert focal_loss(z, y, 0.0) == pytest.approx(bce_with_logits(z, y), abs=1e-12)
    z_easy = np.array([np.log(9.0)])          # p = 0.9 for y = 1
    ratio = bce_with_logits(z_easy, np.array([1.0])) / focal_loss(z_easy, np.array([1.0]), 2.0)
    assert ratio == pytest.approx(100.0)
    zt, yt = T(z, requires_grad=True), T(y)
    p = torch.sigmoid(zt)
    pt = torch.where(yt == 1, p, 1 - p)
    (-((1 - pt) ** 2) * torch.log(pt)).mean().backward()
    eps = 1e-6
    num = np.array([(focal_loss(z + eps * np.eye(30)[i], y) - focal_loss(z - eps * np.eye(30)[i], y)) / (2 * eps)
                    for i in range(30)])
    np.testing.assert_allclose(num, zt.grad.numpy(), atol=1e-7)


def test_heteroscedastic():
    assert fit_heteroscedastic(0) > 0.9
