import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, ExpSineSquared, Matern, WhiteKernel

from gp_regression import (bayes_linreg_predict, fit_hyperparameters, gp_posterior, gp_predict,
                           log_marginal_likelihood, lml_terms, sample_prior, se_kernel)
from gp_solutions import (bayes_opt, expected_improvement, extrapolation_rmse, matern32_kernel,
                          one_noisy_point, periodic_kernel, posterior_one_point)

rng = np.random.default_rng(3)
X = np.sort(rng.uniform(-3, 3, 30))[:, None]
y = np.sin(2 * X.ravel()) + rng.normal(0, 0.15, 30)
Xs = np.linspace(-4, 4, 50)[:, None]


def test_se_kernel_values_and_psd():
    K = se_kernel(X, X, ell=0.8, sf2=2.0)
    assert K[0, 0] == pytest.approx(2.0)
    d = X[3, 0] - X[7, 0]
    assert K[3, 7] == pytest.approx(2.0 * np.exp(-d**2 / (2 * 0.64)))
    assert np.linalg.eigvalsh(K).min() > -1e-10


def test_prior_samples_have_kernel_covariance():
    pts = np.array([[0.0], [0.4], [1.5]])
    F = sample_prior(pts, 100_000, np.random.default_rng(0), ell=0.7, sf2=1.5)
    np.testing.assert_allclose(np.cov(F.T), se_kernel(pts, pts, 0.7, 1.5), atol=0.03)


def test_posterior_matches_explicit_conditioning():
    ell, sf2, sn2 = 0.9, 1.3, 0.05
    K = se_kernel(X, X, ell, sf2) + sn2 * np.eye(len(X))
    Ks = se_kernel(X, Xs, ell, sf2)
    mean_ref = Ks.T @ np.linalg.solve(K, y)
    cov_ref = se_kernel(Xs, Xs, ell, sf2) - Ks.T @ np.linalg.solve(K, Ks)
    mean, cov, lml = gp_posterior(X, y, Xs, ell, sf2, sn2)
    np.testing.assert_allclose(mean, mean_ref, atol=1e-10)
    np.testing.assert_allclose(cov, cov_ref, atol=1e-10)
    from scipy.stats import multivariate_normal
    assert lml == pytest.approx(multivariate_normal(np.zeros(len(X)), K).logpdf(y), rel=1e-10)


def test_noise_free_posterior_interpolates():
    Xo = np.array([[-1.0], [0.3], [2.0]])
    yo = np.array([0.2, -0.5, 1.1])
    mean, cov, _ = gp_posterior(Xo, yo, Xo, 1.0, 1.0, 1e-10)
    np.testing.assert_allclose(mean, yo, atol=1e-6)
    assert np.all(np.diag(cov) < 1e-6)


def test_matches_sklearn_fixed_hyperparameters():
    ell, sf2, sn2 = 0.6, 0.8, 0.03
    kern = ConstantKernel(sf2, "fixed") * RBF(ell, "fixed") + WhiteKernel(sn2, "fixed")
    sk = GaussianProcessRegressor(kern, alpha=0.0, optimizer=None).fit(X, y)
    m_sk, s_sk = sk.predict(Xs, return_std=True)
    mean, cov, lml = gp_posterior(X, y, Xs, ell, sf2, sn2)
    np.testing.assert_allclose(mean, m_sk, atol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.diag(cov) + sn2), s_sk, atol=1e-10)
    assert lml == pytest.approx(sk.log_marginal_likelihood_value_, rel=1e-10)


def test_lml_gradient_matches_finite_differences():
    for theta in [np.log([0.5, 1.0, 0.1]), np.log([2.0, 0.3, 0.01])]:
        _, g = log_marginal_likelihood(theta, X, y, return_grad=True)
        h = 1e-6
        fd = [(log_marginal_likelihood(theta + h * e, X, y) - log_marginal_likelihood(theta - h * e, X, y))
              / (2 * h) for e in np.eye(3)]
        np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-6)


def test_lml_terms_sum_to_lml():
    theta = np.log([0.7, 1.1, 0.05])
    assert sum(lml_terms(theta, X, y)) == pytest.approx(log_marginal_likelihood(theta, X, y))


def test_fitted_hyperparameters_match_sklearn():
    theta, best = fit_hyperparameters(X, y, np.log([1.0, 1.0, 0.1]), n_restarts=3)
    sk = GaussianProcessRegressor(ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.1), alpha=0.0,
                                  n_restarts_optimizer=3, random_state=0).fit(X, y)
    assert best == pytest.approx(sk.log_marginal_likelihood_value_, abs=1e-5)
    ell, sf2, sn2 = np.exp(theta)
    np.testing.assert_allclose([ell, sf2, sn2], [sk.kernel_.k1.k2.length_scale,
                                                 sk.kernel_.k1.k1.constant_value,
                                                 sk.kernel_.k2.noise_level], rtol=1e-3)


def test_weight_space_equals_function_space():
    x = X.ravel()
    P = np.column_stack([np.ones_like(x), x, x**2, x**3])
    xs = Xs.ravel()
    Ps = np.column_stack([np.ones_like(xs), xs, xs**2, xs**3])
    Sp = np.diag([1.0, 0.7, 0.3, 0.1])
    m_w, C_w = bayes_linreg_predict(P, y, Ps, Sp, 0.05)
    m_f, C_f, _ = gp_predict(P @ Sp @ P.T, P @ Sp @ Ps.T, Ps @ Sp @ Ps.T, y, 0.05)
    np.testing.assert_allclose(m_w, m_f, atol=1e-8)
    np.testing.assert_allclose(C_w, C_f, atol=1e-8)


def test_exercise_1_and_2_closed_forms():
    m, v = posterior_one_point(1.0, 0.0, 1.0)
    assert m == pytest.approx(np.exp(-0.5)) and v == pytest.approx(1 - np.exp(-1))
    mean, cov, _ = gp_posterior(np.array([[0.0]]), np.array([1.0]), np.array([[1.0]]), 1.0, 1.0, 1e-12)
    assert m == pytest.approx(mean[0], abs=1e-9) and v == pytest.approx(cov[0, 0], abs=1e-9)
    m2, v2 = one_noisy_point(2.0, 1.5, 0.5)
    mean, cov, _ = gp_posterior(np.array([[0.0]]), np.array([2.0]), np.array([[0.0]]), 1.0, 1.5, 0.5)
    assert m2 == pytest.approx(mean[0]) and v2 == pytest.approx(cov[0, 0])


def test_exercise_3_4_kernels_match_sklearn():
    np.testing.assert_allclose(matern32_kernel(X, Xs, 0.7, 1.0), Matern(0.7, nu=1.5)(X, Xs), atol=1e-12)
    np.testing.assert_allclose(periodic_kernel(X, Xs, 0.9, 1.7),
                               ExpSineSquared(length_scale=0.9, periodicity=1.7)(X, Xs), atol=1e-12)
    assert np.linalg.eigvalsh(periodic_kernel(X, X, 0.9, 1.7)).min() > -1e-9


def test_exercise_4_periodic_kernel_extrapolates():
    r = np.random.default_rng(0)
    xtr = np.sort(r.uniform(0, 4, 30))
    ytr = np.sin(2 * np.pi * xtr / 1.5) + r.normal(0, 0.1, 30)
    xte = np.linspace(4.5, 7, 50)
    fte = np.sin(2 * np.pi * xte / 1.5)
    rmse_per = extrapolation_rmse(lambda A, B: periodic_kernel(A, B, 1.0, 1.5), xtr, ytr, xte, fte, 0.01)
    rmse_se = extrapolation_rmse(lambda A, B: se_kernel(A, B, 0.4, 1.0), xtr, ytr, xte, fte, 0.01)
    assert rmse_per < 0.15 < 0.5 < rmse_se


def test_exercise_5_expected_improvement_and_bo():
    r = np.random.default_rng(1)
    mu, sigma, best = 0.3, 0.5, 0.1
    f = r.normal(mu, sigma, 400_000)
    assert expected_improvement(mu, sigma, best) == pytest.approx(np.maximum(best - f, 0).mean(), abs=2e-3)
    assert expected_improvement(0.0, 0.0, 0.5) == pytest.approx(0.5)

    def obj(x):
        return np.sin(3 * x) + 0.3 * x**2

    grid = np.linspace(-2, 2, 20001)
    xs, ys = bayes_opt(obj, -2, 2, n_init=3, n_iter=10, seed=0)
    assert len(xs) == 13
    assert ys.min() < obj(grid).min() + 0.01
