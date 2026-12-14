import math

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

from ab_testing import (cuped, diff_ci, power_two_proportions, sample_size_two_proportions, simulate_peeking,
                        srm_pvalue, two_proportion_ztest, welch_t)
from ab_testing_solutions import (holm, lehr_n, minimum_detectable_lift, peeking_false_positive_rate,
                                  pocock_nominal_alpha)


def test_sample_size_and_power_are_consistent():
    for p1, p2 in [(0.1, 0.11), (0.2, 0.22), (0.5, 0.45)]:
        n = sample_size_two_proportions(p1, p2)
        assert power_two_proportions(p1, p2, n) >= 0.8
        assert power_two_proportions(p1, p2, n - 5) < 0.8 + 1e-3
    assert sample_size_two_proportions(0.1, 0.11) == 14749


def test_ztest_and_ci_match_statsmodels():
    for x1, n1, x2, n2 in [(1000, 10000, 1080, 10000), (50, 400, 31, 380)]:
        z, p = two_proportion_ztest(x1, n1, x2, n2)
        z_sm, p_sm = proportions_ztest([x2, x1], [n2, n1])
        assert z == pytest.approx(z_sm) and p == pytest.approx(p_sm)
        assert diff_ci(x1, n1, x2, n2) == pytest.approx(confint_proportions_2indep(x2, n2, x1, n1, method="wald"))


def test_welch_and_srm_match_scipy():
    rng = np.random.default_rng(3)
    a, b = rng.normal(0, 1, 50), rng.normal(0.3, 2, 80)
    t, df, p = welch_t(a, b)
    ref = stats.ttest_ind(b, a, equal_var=False)
    assert t == pytest.approx(ref.statistic) and p == pytest.approx(ref.pvalue)
    assert srm_pvalue(50_000, 49_000) == pytest.approx(stats.chisquare([50_000, 49_000]).pvalue)
    assert srm_pvalue(600, 400, share_a=0.6) == pytest.approx(1.0)


def test_simulated_power_matches_formula():
    rng = np.random.default_rng(0)
    n = sample_size_two_proportions(0.2, 0.23)
    xa, xb = rng.binomial(n, 0.2, 3000), rng.binomial(n, 0.23, 3000)
    rej = np.mean([two_proportion_ztest(a, n, b, n)[1] < 0.05 for a, b in zip(xa, xb)])
    assert rej == pytest.approx(0.8, abs=0.03)


def test_peeking_inflates_false_positives():
    r = simulate_peeking(n_sims=3000, seed=2)
    assert r["fixed_horizon"] == pytest.approx(0.05, abs=0.015)
    assert r["peek_every_day"] > 0.15


def test_cuped_reduces_variance_and_keeps_effect():
    rng = np.random.default_rng(1)
    n = 20_000
    x = rng.normal(10, 3, n)
    g = rng.integers(0, 2, n)
    y = 2 * x + rng.normal(0, 3, n) + 0.5 * g
    adj, theta = cuped(y, x)
    rho = np.corrcoef(x, y)[0, 1]
    assert theta == pytest.approx(np.polyfit(x, y, 1)[0])
    assert adj.var() / y.var() == pytest.approx(1 - rho ** 2, rel=1e-6)
    assert adj[g == 1].mean() - adj[g == 0].mean() == pytest.approx(0.5, abs=0.06)


def test_exercise1_and_lehr():
    n = sample_size_two_proportions(0.20, 0.22, power=0.9)
    exact = (stats.norm.ppf(0.975) + stats.norm.ppf(0.9)) ** 2 * (0.16 + 0.22 * 0.78) / 0.02 ** 2
    assert n == math.ceil(exact) and 8700 < n < 8720
    assert lehr_n(50, 2) == 10_000
    assert 2 * (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) ** 2 == pytest.approx(15.7, abs=0.01)


def test_minimum_detectable_lift_round_trip():
    for n in [2_000, 14_749, 100_000]:
        d = minimum_detectable_lift(0.10, n)
        assert power_two_proportions(0.10, 0.10 + d, n) == pytest.approx(0.8, abs=1e-6)
        assert sample_size_two_proportions(0.10, 0.10 + d) == pytest.approx(n, abs=2)
    assert minimum_detectable_lift(0.10, 14_749) == pytest.approx(0.01, abs=1e-4)


def test_holm_matches_statsmodels():
    rng = np.random.default_rng(4)
    for _ in range(50):
        p = rng.uniform(0, 0.1, 6)
        assert np.array_equal(holm(p), multipletests(p, alpha=0.05, method="holm")[0])


def test_pocock_boundary():
    assert peeking_false_positive_rate(0.05, 1) == pytest.approx(0.05, abs=0.002)
    assert pocock_nominal_alpha(2) == pytest.approx(0.0294, abs=0.0015)
    assert pocock_nominal_alpha(5) == pytest.approx(0.0158, abs=0.0015)
