import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import integrate, stats
from sklearn.metrics import log_loss, mutual_info_score

from information_theory import (binary_log_loss, categorical_cross_entropy_from_logits, cross_entropy, entropy,
                                joint_table, kl_divergence, mutual_information)
from information_theory_solutions import (binary_entropy, fit_gaussian_kl, gaussian_kl, information_gain,
                                          perplexity)

rng = np.random.default_rng(3)


def random_dist(k):
    w = rng.random(k)
    return w / w.sum()


def test_entropy_matches_scipy_and_bounds():
    for k in (2, 5, 10):
        p = random_dist(k)
        assert entropy(p) == pytest.approx(stats.entropy(p))
        assert entropy(p, 2) == pytest.approx(stats.entropy(p, base=2))
        assert 0 <= entropy(p) <= np.log(k) + 1e-12
    assert entropy(np.full(6, 1 / 6)) == pytest.approx(np.log(6))
    assert entropy([1.0, 0.0]) == 0.0
    with pytest.raises(ValueError):
        entropy([0.5, 0.6])


def test_kl_identity_nonnegativity_and_asymmetry():
    for _ in range(50):
        p, q = random_dist(4), random_dist(4)
        assert kl_divergence(p, q) == pytest.approx(cross_entropy(p, q) - entropy(p))
        assert kl_divergence(p, q) >= 0
        assert kl_divergence(p, q) == pytest.approx(stats.entropy(p, q))
    assert kl_divergence([0.3, 0.7], [0.3, 0.7]) == pytest.approx(0.0, abs=1e-15)
    assert kl_divergence([0.8, 0.15, 0.05], [0.4, 0.4, 0.2]) != pytest.approx(kl_divergence([0.4, 0.4, 0.2], [0.8, 0.15, 0.05]))
    assert kl_divergence([0.5, 0.5], [1.0, 0.0]) == np.inf
    assert cross_entropy([0.5, 0.5], [1.0, 0.0]) == np.inf


def test_log_losses_match_sklearn_and_torch():
    y = rng.integers(0, 2, 200)
    q = rng.uniform(0.01, 0.99, 200)
    assert binary_log_loss(y, q) == pytest.approx(log_loss(y, q))
    logits = rng.normal(size=(30, 5))
    labels = rng.integers(0, 5, 30)
    ref = F.cross_entropy(torch.tensor(logits), torch.tensor(labels)).item()
    assert categorical_cross_entropy_from_logits(logits, labels) == pytest.approx(ref)
    big = np.array([[1000.0, 0.0], [0.0, 1000.0]])           # no overflow with large logits
    assert categorical_cross_entropy_from_logits(big, [0, 1]) == pytest.approx(0.0, abs=1e-12)


def test_mutual_information_matches_sklearn_and_identities():
    x = rng.integers(0, 4, 3000)
    y = (x + rng.integers(0, 2, 3000)) % 4
    t = joint_table(x, y)
    assert mutual_information(t) == pytest.approx(mutual_info_score(x, y))
    hx, hy, hxy = entropy(t.sum(1)), entropy(t.sum(0)), entropy(t.ravel())
    assert mutual_information(t) == pytest.approx(hx + hy - hxy)
    assert mutual_information(np.outer([0.3, 0.7], [0.2, 0.5, 0.3])) == pytest.approx(0.0, abs=1e-12)
    assert mutual_information(np.diag([0.25] * 4), 2) == pytest.approx(2.0)


def test_binary_entropy_and_perplexity():
    assert binary_entropy(0.5) == pytest.approx(1.0)
    assert binary_entropy(0.9) == pytest.approx(0.4690, abs=1e-4)
    grid = np.linspace(0.01, 0.99, 99)
    assert grid[np.argmax([binary_entropy(t) for t in grid])] == pytest.approx(0.5)
    assert perplexity(np.log(np.full(100, 1 / 50))) == pytest.approx(50)


def test_gaussian_kl_numerical():
    for m1, s1, m2, s2 in [(0, 1, 0, 1), (0, 1, 1, 2), (3, 0.5, -1, 1.5)]:
        integrand = lambda x: stats.norm.pdf(x, m1, s1) * (stats.norm.logpdf(x, m1, s1) - stats.norm.logpdf(x, m2, s2))
        num, _ = integrate.quad(integrand, -30, 30)
        assert gaussian_kl(m1, s1, m2, s2) == pytest.approx(num, abs=1e-7)
    p, q = torch.distributions.Normal(0.0, 1.0), torch.distributions.Normal(1.0, 2.0)
    assert gaussian_kl(0, 1, 1, 2) == pytest.approx(torch.distributions.kl_divergence(p, q).item(), rel=1e-6)


def test_information_gain_equals_mutual_information():
    labels = rng.integers(0, 3, 500)
    feature = labels + rng.normal(0, 1.0, 500)
    mask = feature > 1.0
    assert information_gain(labels, mask) == pytest.approx(mutual_info_score(labels, mask))
    assert information_gain([0, 0, 1, 1], [True, True, False, False]) == pytest.approx(np.log(2))
    assert information_gain([0, 1, 0, 1], [True, True, False, False]) == pytest.approx(0.0, abs=1e-12)


def test_forward_kl_covers_reverse_kl_seeks_mode():
    x = np.linspace(-8, 8, 801)
    p = 0.5 * stats.norm.pdf(x, -3, 0.7) + 0.5 * stats.norm.pdf(x, 3, 0.7)
    p /= p.sum()
    mus, sigmas = np.linspace(-4, 4, 81), np.linspace(0.3, 4, 38)
    mu_f, s_f = fit_gaussian_kl(p, x, "forward", mus, sigmas)
    mu_r, s_r = fit_gaussian_kl(p, x, "reverse", mus, sigmas)
    mix_sd = np.sqrt((p * x ** 2).sum())
    assert abs(mu_f) < 0.11 and s_f == pytest.approx(mix_sd, abs=0.2)   # the grid on [-8, 8] truncates wide Gaussians slightly
    assert abs(abs(mu_r) - 3) < 0.11 and s_r == pytest.approx(0.7, abs=0.1)
