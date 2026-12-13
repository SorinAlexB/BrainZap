"""Tests for chapter 7.9: ELBO, CAVI, KL directions, reparameterization gradients."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from scipy.stats import gamma, norm

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / "src"), str(HERE / "solutions")]

from vi_scratch import (cavi_gaussian, cavi_normal_gamma, elbo_normal_gamma, exact_blr_posterior,  # noqa: E402
                        exact_normal_gamma, fit_meanfield_reparam, grad_log_joint, kl_grid,
                        log_evidence_normal_gamma, normal_pdf, reparam_elbo_grad,
                        reparam_grad_mean, score_function_grad_mean)
from vi_solutions import (elbo_discrete, grad_estimator_std, iw_bound, kl_gaussian,  # noqa: E402
                          meanfield_gaussian)

ARGS = (0.0, 1.0, 2.0, 2.0)          # mu0, lam0, a0, b0


@pytest.fixture(scope="module")
def data():
    return np.random.default_rng(0).normal(2.0, 1.5, size=30)


def test_exact_posterior_identity_and_evidence(data):
    """p(y) = p(y, mu, tau) / p(mu, tau | y) at any point: checks both closed forms."""
    ex = exact_normal_gamma(data, *ARGS)
    for mu, tau in [(1.7, 0.5), (0.3, 2.0)]:
        log_joint = (norm.logpdf(data, mu, 1 / np.sqrt(tau)).sum() + norm.logpdf(mu, 0, 1 / np.sqrt(tau))
                     + gamma.logpdf(tau, 2.0, scale=1 / 2.0))
        log_post = norm.logpdf(mu, ex["mn"], 1 / np.sqrt(tau * ex["lamn"])) + gamma.logpdf(tau, ex["an"], scale=1 / ex["bn"])
        assert log_joint - log_post == pytest.approx(log_evidence_normal_gamma(data, *ARGS), abs=1e-9)


def test_cavi_elbo_increases_and_stays_below_evidence(data):
    q, hist = cavi_normal_gamma(data, *ARGS, n_iter=15)
    assert np.all(np.diff(hist) >= -1e-10)
    assert hist[-1] <= log_evidence_normal_gamma(data, *ARGS)
    assert log_evidence_normal_gamma(data, *ARGS) - hist[-1] < 0.05      # tight for this model
    assert hist[-1] == pytest.approx(elbo_normal_gamma(data, q, *ARGS))


def test_cavi_matches_exact_posterior_moments(data):
    q, _ = cavi_normal_gamma(data, *ARGS, n_iter=30)
    ex = exact_normal_gamma(data, *ARGS)
    assert q["m"] == pytest.approx(ex["mn"])
    assert q["a"] / q["b"] == pytest.approx(ex["an"] / ex["bn"], rel=1e-8)   # same E[tau], provable at the fixed point
    exact_var_mu = ex["bn"] / (ex["lamn"] * (ex["an"] - 1))                  # variance of the Student-t marginal
    assert 1 / q["lam"] < exact_var_mu                                       # mean-field is over-confident
    assert 1 / q["lam"] > 0.9 * exact_var_mu


def test_elbo_equals_evidence_minus_kl_on_exact_factorization():
    """Brute-force check of the ELBO formula against a Monte Carlo estimate."""
    y = np.array([0.5, 1.5, 0.8, 2.2])
    q = {"m": 1.0, "lam": 6.0, "a": 4.0, "b": 3.0}
    rng = np.random.default_rng(0)
    mu = q["m"] + rng.standard_normal(400_000) / np.sqrt(q["lam"])
    tau = gamma.rvs(q["a"], scale=1 / q["b"], size=400_000, random_state=1)
    log_p = (norm.logpdf(y[:, None], mu, 1 / np.sqrt(tau)).sum(0) + norm.logpdf(mu, 0, 1 / np.sqrt(tau))
             + gamma.logpdf(tau, 2.0, scale=1 / 2.0))
    log_q = norm.logpdf(mu, q["m"], 1 / np.sqrt(q["lam"])) + gamma.logpdf(tau, q["a"], scale=1 / q["b"])
    assert elbo_normal_gamma(y, q, *ARGS) == pytest.approx(np.mean(log_p - log_q), abs=0.02)


def test_cavi_gaussian_recovers_mean_and_underestimates_variance():
    rho = 0.9
    S = np.array([[1, rho], [rho, 1]])
    m, v = cavi_gaussian([1.0, -1.0], np.linalg.inv(S), n_iter=200, m_init=[5.0, 5.0])
    np.testing.assert_allclose(m, [1.0, -1.0], atol=1e-8)
    np.testing.assert_allclose(v, 1 - rho**2)
    assert np.all(v < np.diag(S))


def test_kl_direction_reverse_seeks_a_mode_forward_covers_both():
    x = np.linspace(-12, 12, 4801)
    dx = x[1] - x[0]
    p = 0.5 * normal_pdf(x, -3, 1) + 0.5 * normal_pdf(x, 3, 1)
    rev = minimize(lambda t: kl_grid(normal_pdf(x, t[0], np.exp(t[1])), p, dx), (-2, 0), method="Nelder-Mead")
    fwd = minimize(lambda t: kl_grid(p, normal_pdf(x, t[0], np.exp(t[1])), dx), (1, 0), method="Nelder-Mead")
    assert abs(rev.x[0]) == pytest.approx(3.0, abs=0.1) and np.exp(rev.x[1]) == pytest.approx(1.0, abs=0.1)
    assert rev.fun == pytest.approx(np.log(2), abs=0.01)                      # half the mass is missed
    assert fwd.x[0] == pytest.approx(0.0, abs=1e-3)
    assert np.exp(fwd.x[1]) == pytest.approx(np.sqrt(10.0), abs=1e-3)         # moment matching: 1 + 3^2


@pytest.fixture(scope="module")
def blr():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 3))
    X[:, 2] = 0.8 * X[:, 1] + 0.6 * X[:, 2]
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.5 * rng.standard_normal(50)
    return X, y, 0.25, 1.0


def test_reparam_gradient_matches_torch_autograd(blr):
    X, y, sigma2, alpha = blr
    d = X.shape[1]
    m, log_s = np.array([0.3, -0.5, 0.2]), np.array([-1.0, -0.5, 0.1])
    eps = np.random.default_rng(1).standard_normal((7, d))
    gm, gs = reparam_elbo_grad(m, log_s, eps, X, y, sigma2, alpha)
    mt = torch.tensor(m, requires_grad=True)
    lst = torch.tensor(log_s, requires_grad=True)
    w = mt + torch.exp(lst) * torch.tensor(eps)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    log_joint = (-0.5 * ((yt[None, :] - w @ Xt.T) ** 2).sum(1) / sigma2 - 0.5 * alpha * (w**2).sum(1)).mean()
    elbo = log_joint + lst.sum()                                   # entropy of N(m, s^2) = sum log s + const
    elbo.backward()
    np.testing.assert_allclose(gm, mt.grad.numpy(), atol=1e-9)
    np.testing.assert_allclose(gs, lst.grad.numpy(), atol=1e-9)


def test_grad_log_joint_finite_difference(blr):
    X, y, sigma2, alpha = blr
    w = np.array([[0.4, -0.3, 0.9]])

    def f(v):
        return -0.5 * np.sum((y - X @ v) ** 2) / sigma2 - 0.5 * alpha * v @ v

    num = np.array([(f(w[0] + 1e-6 * e) - f(w[0] - 1e-6 * e)) / 2e-6 for e in np.eye(3)])
    np.testing.assert_allclose(grad_log_joint(w, X, y, sigma2, alpha)[0], num, atol=1e-5)


def test_reparam_vi_matches_exact_mean_and_meanfield_std(blr):
    X, y, sigma2, alpha = blr
    mean, cov = exact_blr_posterior(X, y, sigma2, alpha)
    m, s = fit_meanfield_reparam(X, y, sigma2, alpha, 4000, 0.05, 100, np.random.default_rng(1))
    np.testing.assert_allclose(m, mean, atol=0.005)
    optimal_s = 1 / np.sqrt(np.diag(np.linalg.inv(cov)))           # 1 / sqrt(Lambda_ii)
    np.testing.assert_allclose(s, optimal_s, rtol=0.03)
    assert np.all(s < np.sqrt(np.diag(cov)))                       # under-dispersed because w2, w3 are correlated


def test_reparam_has_lower_variance_than_score_function():
    rng = np.random.default_rng(0)
    sc = [score_function_grad_mean(lambda w: w**2, 1.0, 0.5, 1, rng) for _ in range(5000)]
    rp = [reparam_grad_mean(lambda w: 2 * w, 1.0, 0.5, 1, rng) for _ in range(5000)]
    assert np.mean(sc) == pytest.approx(2.0, abs=0.2) and np.mean(rp) == pytest.approx(2.0, abs=0.05)
    assert np.std(sc) > 3 * np.std(rp)


def test_exercise_1_elbo_identity():
    p_xz = np.array([0.1, 0.25, 0.05])                      # p(x, z = k) for the observed x
    q = np.array([0.3, 0.5, 0.2])
    post = p_xz / p_xz.sum()
    kl = np.sum(q * np.log(q / post))
    assert elbo_discrete(np.log(p_xz), q) == pytest.approx(np.log(p_xz.sum()) - kl)
    assert elbo_discrete(np.log(p_xz), post) == pytest.approx(np.log(p_xz.sum()))


def test_exercise_2_kl_gaussian_closed_form_and_asymmetry():
    x = np.linspace(-20, 20, 20001)
    dx = x[1] - x[0]
    assert kl_gaussian(0.3, 1.2, -0.5, 2.0) == pytest.approx(kl_grid(normal_pdf(x, 0.3, 1.2), normal_pdf(x, -0.5, 2.0), dx), abs=1e-6)
    assert kl_gaussian(0, 1, 0, 2) != pytest.approx(kl_gaussian(0, 2, 0, 1))


def test_exercise_3_estimator_variances():
    rng = np.random.default_rng(0)
    mr, sr = grad_estimator_std("reparam", 1.0, 0.5, 1, 20000, rng)
    ms, ss = grad_estimator_std("score", 1.0, 0.5, 1, 20000, rng)
    assert mr == pytest.approx(2.0, abs=0.05) and ms == pytest.approx(2.0, abs=0.2)
    assert sr == pytest.approx(1.0, abs=0.03)
    assert ss > 4 * sr


def test_exercise_4_meanfield_kl_matches_formula():
    rho = 0.8
    var, kl = meanfield_gaussian(rho)
    S = np.array([[1, rho], [rho, 1]])
    Sq = np.diag([var, var])
    direct = 0.5 * (np.trace(np.linalg.inv(S) @ Sq) - 2 + np.log(np.linalg.det(S) / np.linalg.det(Sq)))
    assert kl == pytest.approx(direct)


def test_exercise_5_importance_weighted_bound_is_monotone_and_below_evidence():
    rng = np.random.default_rng(0)
    x, m, s = 1.0, 0.2, 0.9
    vals = [iw_bound(x, m, s, k, 100_000, rng) for k in [1, 2, 5, 20]]
    log_px = norm.logpdf(x, 0, np.sqrt(2))
    assert vals == sorted(vals)
    assert vals[-1] < log_px + 0.01
    assert vals[0] < vals[-1] - 0.1
