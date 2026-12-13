import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower

from hypothesis_tests import (benjamini_hochberg, bonferroni, chi2_independence, one_sample_t_test,
                              paired_t_test, permutation_test, power_two_sample, sample_size_two_sample,
                              simulated_power, welch_t_test)
from hypothesis_tests_solutions import (chi2_goodness_of_fit, fwer_independent, holm, permutation_test_stat,
                                        significant_effect_inflation)

rng = np.random.default_rng(11)


def test_t_tests_match_scipy():
    x, y = rng.normal(1, 2, 15), rng.normal(0, 1, 22)
    assert one_sample_t_test(x, 0.5) == pytest.approx(tuple(stats.ttest_1samp(x, 0.5)))
    assert welch_t_test(x, y) == pytest.approx(tuple(stats.ttest_ind(x, y, equal_var=False)))
    b = rng.normal(0, 1, 15)
    assert paired_t_test(b, x) == pytest.approx(tuple(stats.ttest_rel(x, b)))


def test_chi2_independence_matches_scipy():
    table = np.array([[120, 1880], [145, 1855], [98, 1902]])
    stat, df, p, expected = chi2_independence(table)
    ref = stats.chi2_contingency(table, correction=False)
    assert (stat, df, p) == pytest.approx((ref.statistic, ref.dof, ref.pvalue))
    assert np.allclose(expected, ref.expected_freq)
    assert expected.sum() == pytest.approx(table.sum())


def test_permutation_test_close_to_t_test_and_valid_under_null():
    x, y = rng.normal(0.7, 1, 25), rng.normal(0, 1, 25)
    _, p_perm = permutation_test(x, y, n_perm=5_000)
    assert p_perm == pytest.approx(welch_t_test(x, y)[1], abs=0.02)
    # identical samples: every shuffle is at least as extreme as a zero difference
    assert permutation_test([1.0, 2.0], [1.0, 2.0], n_perm=50)[1] == 1.0
    assert permutation_test(x + 100, y, n_perm=200)[1] == pytest.approx(1 / 201)


def test_null_pvalues_uniform():
    p = np.array([welch_t_test(rng.normal(0, 1, 10), rng.normal(0, 1, 10))[1] for _ in range(4000)])
    assert abs((p <= 0.05).mean() - 0.05) < 0.012
    assert stats.kstest(p, "uniform").pvalue > 0.001


def test_bonferroni_and_bh_match_statsmodels():
    for _ in range(30):
        p = np.concatenate([rng.uniform(size=rng.integers(1, 40)), rng.uniform(0, 0.01, size=rng.integers(0, 10))])
        assert (bonferroni(p) == multipletests(p, method="bonferroni")[0]).all()
        rej, adj = benjamini_hochberg(p)
        sm_rej, sm_adj = multipletests(p, method="fdr_bh")[:2]
        assert (rej == sm_rej).all() and np.allclose(adj, sm_adj)


def test_bh_known_example():
    p = [0.01, 0.04, 0.03, 0.005, 0.5]
    # sorted: .005 .01 .03 .04 .5 vs thresholds .01 .02 .03 .04 .05 -> largest k = 4
    assert benjamini_hochberg(p)[0].tolist() == [True, True, True, True, False]
    assert bonferroni(p).tolist() == [True, False, False, True, False]


def test_power_formula_sample_size_and_simulation():
    assert sample_size_two_sample(0.5) == 63
    assert sample_size_two_sample(0.25) == 252
    exact = TTestIndPower().power(effect_size=0.5, nobs1=64, alpha=0.05)
    assert power_two_sample(0.5, 64) == pytest.approx(exact, abs=0.01)
    assert simulated_power(0.5, 64, n_sim=4000) == pytest.approx(exact, abs=0.025)
    assert power_two_sample(0.0, 50) == pytest.approx(0.05)


def test_fwer_and_goodness_of_fit():
    assert fwer_independent(20) == pytest.approx(0.6415, abs=1e-4)
    assert fwer_independent(13) < 0.5 < fwer_independent(14)
    counts = [18, 22, 16, 25, 9, 30]
    stat, p = chi2_goodness_of_fit(counts, np.full(6, 1 / 6))
    ref = stats.chisquare(counts)
    assert (stat, p) == pytest.approx((ref.statistic, ref.pvalue))


def test_permutation_test_any_statistic():
    x, y = rng.exponential(1, 30), rng.exponential(1, 30) + 0.8
    med = lambda a, b: np.median(a) - np.median(b)
    obs, p = permutation_test_stat(x, y, med, n_perm=3000)
    assert obs == pytest.approx(np.median(x) - np.median(y))
    ref = stats.permutation_test((x, y), med, n_resamples=3000, rng=np.random.default_rng(1)).pvalue
    assert p == pytest.approx(ref, abs=0.02)


def test_holm_matches_statsmodels_and_dominates_bonferroni():
    for _ in range(30):
        p = np.concatenate([rng.uniform(size=20), rng.uniform(0, 0.005, size=rng.integers(0, 8))])
        h = holm(p)
        assert (h == multipletests(p, method="holm")[0]).all()
        assert (h | ~bonferroni(p)).all()      # every Bonferroni rejection is a Holm rejection


def test_winners_curse():
    power_small, est_small = significant_effect_inflation(0.3, 20, n_sim=2000)
    power_big, est_big = significant_effect_inflation(0.3, 400, n_sim=300)
    assert power_small < 0.3 and est_small > 0.6
    assert power_big > 0.95 and est_big == pytest.approx(0.3, abs=0.03)
