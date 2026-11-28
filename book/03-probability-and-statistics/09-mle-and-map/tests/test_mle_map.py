import numpy as np
import pytest
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression, Ridge

from mle_map import (bernoulli_log_likelihood, bernoulli_map, bernoulli_mle, gaussian_log_likelihood,
                     gaussian_mean_map, gaussian_mle, golden_section_max, linreg_map, linreg_mle)
from mle_map_solutions import (exponential_mle, laplace_prior_mean_map, logistic_map, poisson_mle,
                               smoothed_rate)

rng = np.random.default_rng(123)


def test_bernoulli_mle_is_numerical_argmax():
    for _ in range(20):
        x = rng.random(rng.integers(5, 60)) < rng.uniform(0.1, 0.9)
        if x.sum() in (0, x.size):
            continue
        p_num = golden_section_max(lambda p: bernoulli_log_likelihood(p, x), 1e-9, 1 - 1e-9)
        assert p_num == pytest.approx(bernoulli_mle(x), abs=1e-6)


def test_bernoulli_log_likelihood_matches_scipy():
    x = np.array([1, 0, 1, 1, 0])
    assert bernoulli_log_likelihood(0.4, x) == pytest.approx(stats.bernoulli.logpmf(x, 0.4).sum())
    assert bernoulli_log_likelihood(0.0, [0, 0]) == 0.0
    assert bernoulli_log_likelihood(1.0, [1, 0]) == -np.inf


def test_bernoulli_map_is_argmax_of_posterior_and_laplace_smoothing():
    x = np.array([1, 1, 1, 0, 1])
    a, b = 3.0, 5.0
    post = lambda p: bernoulli_log_likelihood(p, x) + stats.beta.logpdf(p, a, b)
    assert golden_section_max(post, 1e-9, 1 - 1e-9) == pytest.approx(bernoulli_map(x, a, b), abs=1e-6)
    assert bernoulli_map([1, 1, 1], 2, 2) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        bernoulli_map(x, 1, 2)


def test_gaussian_mle_matches_scipy_and_gradient_zero():
    x = rng.normal(3, 2, size=40)
    mu, s2 = gaussian_mle(x)
    loc, scale = stats.norm.fit(x)
    assert (mu, s2) == pytest.approx((loc, scale ** 2))
    assert gaussian_log_likelihood(mu, s2, x) == pytest.approx(stats.norm.logpdf(x, mu, np.sqrt(s2)).sum())
    h = 1e-5
    assert (gaussian_log_likelihood(mu + h, s2, x) - gaussian_log_likelihood(mu - h, s2, x)) / (2 * h) == \
        pytest.approx(0, abs=1e-5)
    assert (gaussian_log_likelihood(mu, s2 + h, x) - gaussian_log_likelihood(mu, s2 - h, x)) / (2 * h) == \
        pytest.approx(0, abs=1e-5)


def test_gaussian_mean_map_numerical_and_limits():
    x = rng.normal(10, 3, size=7)
    sigma2, mu0, tau2 = 9.0, 0.0, 4.0
    post = lambda m: gaussian_log_likelihood(m, sigma2, x) + stats.norm.logpdf(m, mu0, np.sqrt(tau2))
    assert golden_section_max(post, -50, 50) == pytest.approx(gaussian_mean_map(x, sigma2, mu0, tau2), abs=1e-6)
    assert gaussian_mean_map(x, sigma2, mu0, 1e12) == pytest.approx(x.mean())
    assert gaussian_mean_map(x, sigma2, mu0, 1e-12) == pytest.approx(mu0, abs=1e-6)


def test_linreg_mle_and_map_vs_numpy_and_sklearn():
    X = rng.normal(size=(30, 4))
    y = X @ np.array([1.0, 2.0, -1.0, 0.5]) + rng.normal(size=30)
    assert np.allclose(linreg_mle(X, y), np.linalg.lstsq(X, y, rcond=None)[0])
    for sigma2, tau2 in [(1.0, 1.0), (4.0, 0.5), (0.5, 100.0)]:
        sk = Ridge(alpha=sigma2 / tau2, fit_intercept=False).fit(X, y).coef_
        assert np.allclose(linreg_map(X, y, sigma2, tau2), sk)


def test_poisson_and_exponential_mle():
    x = rng.poisson(4.2, size=500)
    lam = optimize.minimize_scalar(lambda l: -stats.poisson.logpmf(x, l).sum(), bounds=(0.1, 20),
                                   method="bounded").x
    assert poisson_mle(x) == pytest.approx(lam, abs=1e-4)
    e = rng.exponential(scale=2.0, size=500)
    _, scale = stats.expon.fit(e, floc=0)
    assert exponential_mle(e) == pytest.approx(1 / scale)
    with pytest.raises(ValueError):
        poisson_mle([])


def test_smoothed_rate_is_beta_map():
    k, n, r, m = 3, 10, 0.05, 40
    a, b = 1 + m * r, 1 + m * (1 - r)
    assert smoothed_rate(k, n, r, m) == pytest.approx((k + a - 1) / (n + a + b - 2))
    assert smoothed_rate(0, 0, r, m) == pytest.approx(r)
    assert smoothed_rate(3000, 10_000, r, m) == pytest.approx(0.3, abs=0.002)


def test_laplace_prior_soft_thresholding():
    for xbar_shift in [-3.0, -0.05, 0.0, 0.02, 2.5]:
        x = rng.normal(0, 1, size=10)
        x = x - x.mean() + xbar_shift
        sigma2, s = 1.0, 0.5
        obj = lambda m: -(len(x) * (m - x.mean()) ** 2 / (2 * sigma2) + abs(m) / s)
        assert laplace_prior_mean_map(x, sigma2, s) == pytest.approx(golden_section_max(obj, -10, 10), abs=1e-6)
    x = np.full(10, 0.1)
    assert laplace_prior_mean_map(x, 1.0, 0.5) == 0.0


def test_logistic_mle_and_map_match_sklearn():
    X = rng.normal(size=(200, 2))
    logits = 1.5 * X[:, 0] - 1.0 * X[:, 1] + 0.3
    y = (rng.random(200) < 1 / (1 + np.exp(-logits))).astype(float)
    Xb = np.column_stack([X, np.ones(200)])
    sk = LogisticRegression(C=np.inf, max_iter=10_000, tol=1e-10).fit(X, y)
    ours = logistic_map(Xb, y, steps=30_000, lr=0.5)
    assert np.allclose(ours, np.r_[sk.coef_[0], sk.intercept_], atol=1e-3)
    # sklearn's L2 objective 0.5*|w|^2 + C*sum(logloss) is MAP with prior N(0, C I) (intercept unpenalized).
    C = 0.05
    sk2 = LogisticRegression(C=C, max_iter=10_000, tol=1e-10, fit_intercept=False).fit(X, y)
    ours2 = logistic_map(X, y, tau2=C, steps=30_000, lr=0.5)
    assert np.allclose(ours2, sk2.coef_[0], atol=1e-3)
