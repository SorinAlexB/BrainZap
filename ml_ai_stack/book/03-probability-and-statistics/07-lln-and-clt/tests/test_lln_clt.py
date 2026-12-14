import math

import numpy as np
import pytest
from scipy import integrate, stats

from lln_clt import (berry_esseen_bound, binomial_normal_approx, chebyshev_bound, ks_to_normal,
                     lln_bound, markov_bound, monte_carlo_interval, normal_cdf, running_mean,
                     standardized_means)
from lln_clt_solutions import (berry_esseen_bernoulli, bernoulli_rho, binomial_sup_error,
                               dice_miss_rate, minibatch_gradients, n_chebyshev, n_clt,
                               pareto_coverage, examples_needed, twelve_uniforms)


def test_normal_cdf_matches_scipy():
    z = np.linspace(-5, 5, 101)
    assert np.allclose(normal_cdf(z), stats.norm.cdf(z))


def test_markov_and_chebyshev_hold():
    x = np.random.default_rng(0).exponential(1.0, 500_000)
    for a in [0.5, 2, 5]:
        assert np.mean(x >= a) <= markov_bound(1.0, a)
    for k in [1.5, 2, 3]:
        assert np.mean(np.abs(x - 1) >= k) <= chebyshev_bound(k)
    assert markov_bound(1.0, 0.5) == 1.0
    with pytest.raises(ValueError):
        markov_bound(1.0, 0)
    with pytest.raises(ValueError):
        chebyshev_bound(-1)


def test_lln_running_mean_converges():
    rolls = np.random.default_rng(1).integers(1, 7, 200_000)
    rm = running_mean(rolls)
    assert rm[0] == rolls[0]
    assert abs(rm[-1] - 3.5) < 4 * math.sqrt(35 / 12 / rolls.size)
    assert lln_bound(35 / 12, 10_000, 0.1) == pytest.approx(0.029166, rel=1e-3)


def test_clt_ks_distance_shrinks_for_exponential():
    f = lambda r, s: r.exponential(1.0, size=s)
    d = [ks_to_normal(standardized_means(f, n, 20_000, 1.0, 1.0, seed=n)) for n in (1, 16, 256)]
    assert d[0] > d[1] > d[2]
    assert d[2] < 0.03
    z = standardized_means(f, 64, 5_000, 1.0, 1.0, seed=9)
    assert math.isclose(ks_to_normal(z), stats.kstest(z, "norm").statistic, rel_tol=1e-9)


def test_exact_gamma_error_below_berry_esseen():
    rho, _ = integrate.quad(lambda t: abs(t - 1) ** 3 * math.exp(-t), 0, np.inf)
    assert math.isclose(rho, 12 / math.e - 2, rel_tol=1e-8)
    grid = np.linspace(-4, 6, 4001)
    for n in [4, 16, 64]:
        exact = stats.gamma(a=n, scale=1 / n).cdf(1 + grid / math.sqrt(n))
        assert np.max(np.abs(exact - stats.norm.cdf(grid))) <= berry_esseen_bound(rho, 1.0, n)


def test_binomial_normal_approximation():
    exact = stats.binom.cdf(412, 500, 0.85)
    with_cc = binomial_normal_approx(412, 500, 0.85)
    without = binomial_normal_approx(412, 500, 0.85, continuity=False)
    assert abs(with_cc - exact) < abs(without - exact)
    assert abs(with_cc - exact) < 0.005


def test_monte_carlo_interval_matches_scipy():
    s = np.random.default_rng(2).normal(5, 2, 300)
    m, lo, hi = monte_carlo_interval(s, z=stats.norm.ppf(0.975))
    lo2, hi2 = stats.norm.interval(0.95, loc=s.mean(), scale=stats.sem(s))
    assert math.isclose(lo, lo2) and math.isclose(hi, hi2)


def test_cauchy_mean_does_not_concentrate():
    means = np.random.default_rng(3).standard_cauchy((20_000, 100)).mean(axis=1)
    iqr = np.subtract(*np.percentile(means, [75, 25]))
    assert 1.85 < iqr < 2.15            # same as one draw: IQR = 2
    assert stats.kstest(means, "cauchy").pvalue > 0.001


def test_exercise_1_examples_needed():
    assert examples_needed() == 900
    assert examples_needed(z=1.96) == 3458


def test_exercise_2_chebyshev_vs_clt():
    assert n_chebyshev(35 / 12, 0.1, 0.05) == 5834
    n = n_clt(35 / 12, 0.1, 0.05)
    assert n == 1121
    miss = dice_miss_rate(n, reps=20_000, seed=0)
    assert abs(miss - 0.05) < 4 * math.sqrt(0.05 * 0.95 / 20_000) + 0.005


def test_exercise_3_twelve_uniforms():
    z = twelve_uniforms(200_000, seed=1)
    assert abs(z.mean()) < 4 / math.sqrt(z.size)
    assert abs(z.var() - 1) < 0.01
    assert ks_to_normal(z) < 0.01
    assert np.mean(np.abs(z) > 3) < 2 * stats.norm.sf(3)


def test_exercise_4_minibatch():
    full, out, var_point = minibatch_gradients()
    for b, (mean_g, b_var) in out.items():
        assert abs(mean_g - full) < 4 * math.sqrt(var_point / b / 4_000)
        assert abs(b_var / var_point - 1) < 0.1


def test_exercise_5_pareto():
    med, cov = pareto_coverage(1_000, seed=0)
    assert 2.6 < med < 3.1
    assert cov < 0.92


def test_exercise_6_berry_esseen_bernoulli():
    p = 0.1
    assert math.isclose(bernoulli_rho(p), stats.bernoulli(p).expect(lambda x: abs(x - p) ** 3))
    exact = binomial_sup_error(100, p)
    bound = berry_esseen_bernoulli(100, p)
    assert exact <= bound
    assert 0.05 < exact < 0.2
