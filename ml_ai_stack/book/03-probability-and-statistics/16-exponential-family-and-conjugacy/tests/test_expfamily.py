import numpy as np
import pytest
from scipy import stats
from sklearn.linear_model import PoissonRegressor

from expfamily import (Bernoulli, Categorical, Gaussian1D, Poisson, beta_bernoulli, dirichlet_categorical,
                       gamma_exponential, gamma_poisson, gamma_poisson_predictive, inverse_gamma_normal_variance,
                       inverse_wishart_normal, normal_normal, sufficient_statistic_check)
from expfamily_solutions import (exponential_log_pdf, poisson_A_derivatives, poisson_loglik_ratio,
                                 poisson_regression_newton, predictive_pmf)

rng = np.random.default_rng(4)


def test_sufficient_statistic_constant():
    vals = sufficient_statistic_check(7, 3, [0.05, 0.3, 0.8])
    assert np.allclose(vals, 1 / 35)


def test_log_pdfs_match_scipy():
    xs = np.arange(6)
    assert np.allclose(Poisson().log_pdf(xs, [np.log(2.2)]), stats.poisson(2.2).logpmf(xs))
    assert np.allclose(Bernoulli().log_pdf(np.array([0, 1]), [np.log(0.3 / 0.7)]), stats.bernoulli(0.3).logpmf([0, 1]))
    G = Gaussian1D()
    x = np.linspace(-2, 4, 9)
    assert np.allclose(G.log_pdf(x, G.to_natural(1.0, 1.7)), stats.norm(1.0, np.sqrt(1.7)).logpdf(x))


def test_gaussian_natural_roundtrip():
    G = Gaussian1D()
    mu, s2 = G.from_natural(G.to_natural(-0.4, 3.0))
    assert np.isclose(mu, -0.4) and np.isclose(s2, 3.0)


@pytest.mark.parametrize("fam,theta", [(Poisson(), [0.7]), (Bernoulli(), [-0.4]), (Gaussian1D(), [0.75, -0.25])])
def test_grad_and_hessian_of_A_are_mean_and_cov(fam, theta):
    theta = np.array(theta)
    grad, hess = fam.grad_log_partition(theta), fam.hess_log_partition(theta)
    if isinstance(fam, Poisson):
        x = np.arange(0, 80)
    elif isinstance(fam, Bernoulli):
        x = np.array([0, 1])
    else:
        x = None
    if x is not None:
        w = np.exp(fam.log_pdf(x, theta))
        phi = fam.suff_stat(x).reshape(len(x), -1)
        m = (w[:, None] * phi).sum(axis=0)
        C = (w[:, None, None] * (phi[:, :, None] * phi[:, None, :])).sum(axis=0) - np.outer(m, m)
        assert np.allclose(grad, m, atol=1e-6) and np.allclose(hess, C, atol=1e-4)
    else:
        assert np.allclose(grad, [1.5, 4.25], atol=1e-5)
        assert np.allclose(hess, [[2, 6], [6, 26]], atol=1e-3)


def test_mle_is_moment_matching():
    x = rng.poisson(3.0, 300)
    assert np.isclose(np.exp(Poisson().mle(x)[0]), x.mean())
    y = rng.normal(1.0, 2.0, 300)
    mu, s2 = Gaussian1D.from_natural(Gaussian1D().mle(y))
    assert np.isclose(mu, y.mean()) and np.isclose(s2, y.var())


def test_categorical_mle():
    z = rng.choice(3, size=500, p=[0.2, 0.5, 0.3])
    th = Categorical(3).mle(z)
    e = np.append(np.exp(th), 1.0)
    assert np.allclose(e / e.sum(), np.bincount(z, minlength=3) / 500)


def test_conjugate_updates_are_additions():
    assert beta_bernoulli(2, 3, [1, 0, 1, 1]) == (5, 4)
    assert gamma_poisson(2, 1, [3, 4]) == (9, 3)
    assert gamma_exponential(2, 1, [0.5, 1.5]) == (4, 3)
    assert np.allclose(dirichlet_categorical([1, 1, 1], [0, 0, 2], 3), [3, 1, 2])


def test_normal_normal_precision_weighting():
    d = rng.normal(1, 2, 10)
    m, v = normal_normal(0.0, 4.0, 4.0, d)
    assert np.isclose(1 / v, 1 / 4 + 10 / 4)
    assert np.isclose(m, v * (0 / 4 + d.sum() / 4))


def test_inverse_wishart_1d_equals_inverse_gamma():
    d = rng.normal(0.5, 1.3, 25)
    a, b = inverse_gamma_normal_variance(3.0, 2.0, 0.5, d)
    Psi, nu = inverse_wishart_normal(np.array([[4.0]]), 6.0, [0.5], d[:, None])
    assert np.isclose(Psi[0, 0] / 2, b) and np.isclose(nu / 2, a)


def test_posteriors_match_grid():
    x = (rng.random(20) < 0.4).astype(int)
    g = np.linspace(1e-4, 1 - 1e-4, 20001)
    lp = stats.beta(2, 3).logpdf(g) + x.sum() * np.log(g) + (20 - x.sum()) * np.log1p(-g)
    w = np.exp(lp - lp.max())
    w /= np.trapezoid(w, g)
    a, b = beta_bernoulli(2.0, 3.0, x)
    assert np.allclose(w, stats.beta(a, b).pdf(g), atol=1e-6)


def test_predictive_matches_nbinom():
    data = rng.poisson(3, 12)
    a, b = 2.0 + data.sum(), 1.0 + 12
    for k in range(6):
        ref = stats.nbinom(n=a, p=b / (b + 1)).pmf(k)
        assert np.isclose(predictive_pmf(2.0, 1.0, data, k), ref)
        assert np.isclose(gamma_poisson_predictive(a, b, k), ref)


def test_exercise_exponential():
    x = np.linspace(0.1, 4, 8)
    assert np.allclose(exponential_log_pdf(x, -1.7), stats.expon(scale=1 / 1.7).logpdf(x))


def test_exercise_loglik_ratio_constant():
    x, y = [1, 4, 2], [3, 3, 1]
    r = [poisson_loglik_ratio(x, y, lam) for lam in (0.5, 2.0, 7.0)]
    assert np.allclose(r, r[0])


def test_exercise_A_derivatives():
    th = 0.3
    assert np.allclose(poisson_A_derivatives(th), [np.exp(th)] * 2)
    assert np.isclose(Poisson().grad_log_partition([th])[0], np.exp(th), atol=1e-6)


def test_exercise_poisson_regression():
    X = np.column_stack([np.ones(300), rng.normal(size=300), rng.normal(size=300)])
    y = rng.poisson(np.exp(X @ np.array([0.2, 0.4, -0.3])))
    w = poisson_regression_newton(X, y)
    sk = PoissonRegressor(alpha=0.0, tol=1e-12, max_iter=1000).fit(X[:, 1:], y)
    assert np.allclose(w, np.r_[sk.intercept_, sk.coef_], atol=1e-4)
