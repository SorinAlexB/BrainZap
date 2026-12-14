import math

import numpy as np
import pytest
from scipy import stats
from statsmodels.tsa.stattools import acf

from mcmc_samplers import (autocorrelation, effective_sample_size, gibbs_bivariate_normal,
                           gibbs_normal_model, integrated_autocorr_time, mh_transition_matrix,
                           rw_metropolis, split_rhat)
from mcmc_solutions import (gibbs_discrete, hmc, independence_sampler, leapfrog, mh_acceptance,
                            thinned_ess)


def ring_proposal(k):
    Q = np.zeros((k, k))
    for i in range(k):
        Q[i, (i + 1) % k] += 0.5
        Q[i, (i - 1) % k] += 0.5
    return Q


def test_mh_matrix_is_stochastic_reversible_and_stationary():
    r = np.random.default_rng(0)
    for k in [3, 5, 8]:
        target = r.uniform(0.1, 5, k)
        Q = r.uniform(0.1, 1, (k, k))          # asymmetric proposal: Hastings correction matters
        Q /= Q.sum(1, keepdims=True)
        P = mh_transition_matrix(target, Q)
        pi = target / target.sum()
        assert np.all(P >= -1e-15)
        np.testing.assert_allclose(P.sum(1), 1.0)
        np.testing.assert_allclose(pi[:, None] * P, (pi[:, None] * P).T, atol=1e-14)
        np.testing.assert_allclose(pi @ P, pi, atol=1e-14)
        np.testing.assert_allclose(np.linalg.matrix_power(P, 200)[0], pi, atol=1e-8)


def test_rw_metropolis_matches_beta_posterior():
    def lp(x):
        return -np.inf if not 0 < x[0] < 1 else 8 * np.log(x[0]) + 14 * np.log1p(-x[0])

    ch, acc = rw_metropolis(lp, [0.5], 30_000, 0.15, np.random.default_rng(1))
    d = ch[1000:, 0]
    ex = stats.beta(9, 15)
    se = d.std() / np.sqrt(effective_sample_size(d))
    assert abs(d.mean() - ex.mean()) < 4 * se
    assert d.std() == pytest.approx(ex.std(), rel=0.05)
    assert 0.3 < acc < 0.8


def test_rw_metropolis_2d_gaussian_covariance():
    S = np.array([[2.0, 0.8], [0.8, 1.0]])
    Si = np.linalg.inv(S)
    ch, _ = rw_metropolis(lambda x: -0.5 * x @ Si @ x, [0.0, 0.0], 60_000, 1.0, np.random.default_rng(2))
    np.testing.assert_allclose(np.cov(ch[2000:].T), S, atol=0.12)


def test_gibbs_bivariate_normal_autocorrelation_is_rho_squared():
    for rho in [0.3, 0.8]:
        g = gibbs_bivariate_normal(rho, 40_000, np.random.default_rng(3))
        assert autocorrelation(g[:, 0], 1)[1] == pytest.approx(rho**2, abs=0.02)
        assert np.corrcoef(g.T)[0, 1] == pytest.approx(rho, abs=0.02)
        np.testing.assert_allclose(g.var(0), 1.0, atol=0.05)


def test_gibbs_normal_model_matches_exact_posterior():
    y = np.random.default_rng(4).normal(5.0, 2.0, 15)
    mu0, k0, a0, b0 = 0.0, 0.1, 2.0, 2.0
    d = gibbs_normal_model(y, mu0, k0, a0, b0, 20_000, np.random.default_rng(5))[500:]
    n, yb = y.size, y.mean()
    kn, an = k0 + n, a0 + n / 2
    mn = (k0 * mu0 + n * yb) / kn
    bn = b0 + 0.5 * np.sum((y - yb) ** 2) + k0 * n * (yb - mu0) ** 2 / (2 * kn)
    mu_ex = stats.t(df=2 * an, loc=mn, scale=np.sqrt(bn / (an * kn)))
    s2_ex = stats.invgamma(an, scale=bn)
    assert d[:, 0].mean() == pytest.approx(mu_ex.mean(), abs=0.02)
    assert d[:, 0].std() == pytest.approx(mu_ex.std(), rel=0.03)
    assert d[:, 1].mean() == pytest.approx(s2_ex.mean(), rel=0.02)
    np.testing.assert_allclose(np.quantile(d[:, 1], [0.1, 0.5, 0.9]), s2_ex.ppf([0.1, 0.5, 0.9]), rtol=0.03)


def test_autocorrelation_matches_statsmodels():
    x = gibbs_bivariate_normal(0.9, 3000, np.random.default_rng(6))[:, 0]
    np.testing.assert_allclose(autocorrelation(x, 50), acf(x, nlags=50, fft=True), atol=1e-10)


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.8])
def test_integrated_autocorr_time_on_ar1(phi):
    r = np.random.default_rng(7)
    x = np.empty(100_000)
    x[0] = 0.0
    e = r.standard_normal(x.size)
    for t in range(1, x.size):
        x[t] = phi * x[t - 1] + e[t]
    assert integrated_autocorr_time(x) == pytest.approx((1 + phi) / (1 - phi), rel=0.1)
    assert effective_sample_size(x) == pytest.approx(x.size / integrated_autocorr_time(x))


def test_split_rhat_detects_disagreement():
    r = np.random.default_rng(8)
    good = r.standard_normal((4, 2000))
    assert split_rhat(good) < 1.01
    bad = good + np.array([[-4.0], [-4.0], [4.0], [4.0]])
    assert split_rhat(bad) > 2.0
    drifting = good + np.linspace(0, 3, 2000)[None, :]      # every chain still moving: split halves disagree
    assert split_rhat(drifting) > 1.1


def test_exercise_1_acceptance():
    assert mh_acceptance(0.0, -1.5**2 / 2) == pytest.approx(math.exp(-1.125))
    assert mh_acceptance(-1.125, 0.0) == 1.0
    assert mh_acceptance(0.0, 0.0, log_q_forward=np.log(0.8), log_q_backward=np.log(0.2)) == pytest.approx(0.25)


def test_exercise_2_hastings_correction_matters():
    def log_t(x):
        return 8 * np.log(x) + 14 * np.log(1 - x)

    def log_q(x):
        return 2 * np.log(x) + np.log(1 - x)

    def draw_q(r):
        return r.beta(3, 2)

    right = independence_sampler(log_t, log_q, draw_q, 0.5, 20_000, np.random.default_rng(0), True)[1000:]
    wrong = independence_sampler(log_t, log_q, draw_q, 0.5, 20_000, np.random.default_rng(0), False)[1000:]
    assert right.mean() == pytest.approx(9 / 24, abs=0.006)
    assert wrong.mean() == pytest.approx(11 / 27, abs=0.006)


def test_exercise_3_gibbs_discrete_table():
    table = np.array([[0.10, 0.05, 0.05], [0.05, 0.30, 0.05], [0.05, 0.05, 0.30]])
    s = gibbs_discrete(table, 30_000, np.random.default_rng(1))
    freq = np.zeros((3, 3))
    np.add.at(freq, (s[:, 0], s[:, 1]), 1)
    np.testing.assert_allclose(freq / freq.sum(), table, atol=0.015)


def test_exercise_4_thinning_never_increases_ess():
    g = gibbs_bivariate_normal(0.9, 40_000, np.random.default_rng(2))[:, 0]
    full = effective_sample_size(g)
    for k in [2, 5, 10, 20]:
        assert thinned_ess(g, k) <= full * 1.05             # 5% slack for estimation noise


def test_exercise_5_leapfrog_and_hmc():
    S = np.array([[1.0, 0.95], [0.95, 1.0]])
    Si = np.linalg.inv(S)

    def log_p(x):
        return -0.5 * x @ Si @ x

    def grad(x):
        return -Si @ x

    q0, p0 = np.array([0.5, -0.2]), np.array([1.0, 0.3])
    q1, p1 = leapfrog(q0, p0, grad, 0.1, 20)
    q2, p2 = leapfrog(q1, -p1, grad, 0.1, 20)                    # reversibility
    np.testing.assert_allclose(q2, q0, atol=1e-10)
    np.testing.assert_allclose(-p2, p0, atol=1e-10)
    h = lambda q, p: -log_p(q) + 0.5 * p @ p
    assert abs(h(q1, p1) - h(q0, p0)) < 0.05                      # energy nearly conserved
    ch, acc = hmc(log_p, grad, [0.0, 0.0], 4000, 0.15, 15, np.random.default_rng(3))
    np.testing.assert_allclose(np.cov(ch[200:].T), S, atol=0.1)
    gibbs = gibbs_bivariate_normal(0.95, 4000, np.random.default_rng(3))
    assert effective_sample_size(ch[200:, 0]) > 5 * effective_sample_size(gibbs[200:, 0])
    assert acc > 0.8
