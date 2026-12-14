import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn.linear_model import BayesianRidge

from bayes_linreg import (evidence_maximization, kernel_predict, log_evidence, log_evidence_weight_space, map_ridge,
                          poly_features, posterior, predictive, sequential_posterior)
from bayes_linreg_solutions import (best_prior_precision, grid_posterior_moments, prior_variance_for_ridge,
                                    scalar_posterior, variance_after_extra_point)

rng = np.random.default_rng(5)
x = np.sort(rng.uniform(-1, 1, 15))
y = 0.5 - 1.5 * x + 2 * x**2 + rng.normal(0, 0.2, 15)
Phi = poly_features(x, 2)


def test_posterior_precision_form():
    m, S = posterior(Phi, y, np.zeros(3), np.eye(3), 0.04)
    assert np.allclose(np.linalg.inv(S), np.eye(3) + Phi.T @ Phi / 0.04)
    assert np.allclose(m, S @ Phi.T @ y / 0.04)


def test_map_is_ridge_and_wide_prior_is_ols():
    m, _ = posterior(Phi, y, np.zeros(3), 0.5 * np.eye(3), 0.04)
    assert np.allclose(m, map_ridge(Phi, y, 0.04 / 0.5))
    wide, _ = posterior(Phi, y, np.zeros(3), 1e9 * np.eye(3), 0.04)
    assert np.allclose(wide, np.linalg.lstsq(Phi, y, rcond=None)[0], atol=1e-6)


def test_sequential_equals_batch_with_nonzero_prior_mean():
    m0, S0 = np.array([1.0, 0.0, -1.0]), np.diag([1.0, 2.0, 0.5])
    a = posterior(Phi, y, m0, S0, 0.1)
    b = sequential_posterior(Phi, y, m0, S0, 0.1)
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_predictive_variance_at_least_noise_and_widens_away():
    m, S = posterior(Phi, y, np.zeros(3), np.eye(3), 0.04)
    xs = np.array([0.0, 1.0, 3.0, 8.0])
    _, var = predictive(poly_features(xs, 2), m, S, 0.04)
    assert np.all(var >= 0.04) and np.all(np.diff(var[1:]) > 0)


def test_posterior_matches_grid_and_monte_carlo():
    P = poly_features(x, 1)
    m, S = posterior(P, y, np.zeros(2), np.eye(2), 0.04)
    gm, gc = grid_posterior_moments(P, y, 0.04, 1.0, half_width=3.0, num=301)
    assert np.allclose(m, gm, atol=1e-3) and np.allclose(S, gc, atol=1e-3)
    # importance sampling with the prior as proposal
    w = rng.normal(size=(400000, 2))
    logl = -0.5 * ((y[None, :] - w @ P.T) ** 2).sum(axis=1) / 0.04
    wt = np.exp(logl - logl.max())
    wt /= wt.sum()
    assert np.allclose(wt @ w, m, atol=0.03)


def test_evidence_equals_scipy_and_weight_space():
    m0, S0 = np.array([0.2, 0.0, 0.1]), np.diag([1.0, 0.5, 2.0])
    ref = multivariate_normal(Phi @ m0, Phi @ S0 @ Phi.T + 0.09 * np.eye(15)).logpdf(y)
    assert log_evidence(Phi, y, m0, S0, 0.09) == pytest.approx(ref)
    assert log_evidence_weight_space(Phi, y, m0, S0, 0.09) == pytest.approx(ref)


def test_evidence_prefers_true_degree():
    ev = [log_evidence(poly_features(x, d), y, np.zeros(d + 1), np.eye(d + 1), 0.04) for d in range(6)]
    assert int(np.argmax(ev)) == 2


def test_kernel_route_equals_weight_space():
    Ps = poly_features(np.linspace(-2, 2, 11), 2)
    S0 = np.diag([1.0, 0.5, 0.25])
    m, S = posterior(Phi, y, np.zeros(3), S0, 0.04)
    mw, vw = predictive(Ps, m, S, 0.04, noisy=False)
    mk, Ck = kernel_predict(Phi, y, Ps, S0, 0.04)
    assert np.allclose(mw, mk) and np.allclose(vw, np.diag(Ck))


def test_evidence_maximization_matches_bayesian_ridge():
    P = poly_features(x, 4)
    a, lam = evidence_maximization(P, y)
    br = BayesianRidge(fit_intercept=False, alpha_1=0, alpha_2=0, lambda_1=0, lambda_2=0, tol=1e-12, max_iter=5000).fit(P, y)
    assert a == pytest.approx(br.alpha_, rel=1e-6) and lam == pytest.approx(br.lambda_, rel=1e-6)
    m, S = posterior(P, y, np.zeros(5), np.eye(5) / lam, 1 / a)
    assert np.allclose(m, br.coef_, atol=1e-6) and np.allclose(S, br.sigma_, atol=1e-6)


def test_exercises():
    tau2 = prior_variance_for_ridge(3.0, 0.04)
    m, _ = posterior(Phi, y, np.zeros(3), tau2 * np.eye(3), 0.04)
    assert np.allclose(m, map_ridge(Phi, y, 3.0))
    assert scalar_posterior(2.0, 3.0, 1.0, 0.5) == pytest.approx((4 / 3, 1 / 9))
    before, after = variance_after_extra_point(Phi, np.array([1.0, 0.3, 0.09]), np.array([1.0, 0.5, 0.25]), 1.0, 0.04)
    assert after <= before
    lams = np.logspace(-3, 3, 61)
    best = best_prior_precision(Phi, y, 0.04, lams)
    scores = [log_evidence(Phi, y, np.zeros(3), np.eye(3) / lam, 0.04) for lam in lams]
    assert best == lams[int(np.argmax(scores))]
