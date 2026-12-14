import math

import numpy as np
import pytest
from scipy import stats

from bootstrap_scratch import (bca_quantile_levels, bootstrap_distribution, bootstrap_se, ci_basic,
                               ci_bca, ci_normal, ci_percentile, coverage,
                               finite_population_correction, jackknife, sampling_distribution)
from bootstrap_scratch_solutions import (ar1_se_comparison, coverage_n200, distinct_fraction,
                                         median_se_formula, median_se_simulated, n_for_se,
                                         paired_difference_ci, paired_models, se_of_mean)

DATA = np.random.default_rng(1).lognormal(10, 1, size=40)


@pytest.mark.parametrize("stat", [np.mean, np.median, np.std])
@pytest.mark.parametrize("method", ["percentile", "basic", "BCa"])
def test_intervals_match_scipy_exactly(stat, method):
    res = stats.bootstrap((DATA,), stat, n_resamples=4999, method=method, rng=np.random.default_rng(7))
    boot = bootstrap_distribution(DATA, stat, 4999, seed=7)
    assert np.array_equal(res.bootstrap_distribution, boot)
    assert math.isclose(res.standard_error, bootstrap_se(boot))
    theta = float(stat(DATA, axis=-1))
    ours = {"percentile": ci_percentile(boot), "basic": ci_basic(boot, theta),
            "BCa": ci_bca(DATA, stat, boot)}[method]
    assert np.allclose(ours, tuple(res.confidence_interval), rtol=1e-12)


def test_jackknife_leaves_one_out():
    x = np.array([1.0, 2.0, 4.0, 8.0])
    assert np.allclose(jackknife(x, np.mean), [14 / 3, 13 / 3, 11 / 3, 7 / 3])
    # jackknife SE of the mean equals s / sqrt(n)
    jk = jackknife(DATA, np.mean)
    n = DATA.size
    se_jk = math.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum())
    assert math.isclose(se_jk, stats.sem(DATA))


def test_bca_reduces_to_percentile_without_bias_or_skew():
    x = np.arange(-50, 51, dtype=float)               # symmetric data
    boot = bootstrap_distribution(x, np.mean, 4000, seed=0)
    a1, a2, z0, a = bca_quantile_levels(x, np.mean, boot)
    assert abs(a) < 1e-12
    assert abs(z0) < 0.05
    assert abs(a1 - 0.025) < 0.01 and abs(a2 - 0.975) < 0.01


def test_sampling_distribution_se_and_fpc():
    pop = np.random.default_rng(2).normal(100, 15, 20_000)
    means = sampling_distribution(pop, np.mean, 100, 2_000, seed=3)
    se = pop.std() / 10
    assert abs(means.std() - se) < 0.06 * se
    half = sampling_distribution(pop, np.mean, 10_000, 300, seed=4)
    fpc = finite_population_correction(20_000, 10_000)
    assert abs(half.std() - pop.std() / 100 * fpc) < 0.15 * pop.std() / 100 * fpc
    with_repl = sampling_distribution(pop, np.mean, 100, 2_000, replace=True, seed=5)
    assert abs(with_repl.std() - se) < 0.06 * se


def test_bootstrap_se_close_to_formula_for_mean():
    x = np.random.default_rng(6).normal(0, 2, 400)
    boot = bootstrap_distribution(x, np.mean, 4000, seed=1)
    # bootstrap SE uses the plug-in sd (ddof=0): sqrt((n-1)/n) * s / sqrt(n)
    expected = x.std(ddof=0) / math.sqrt(x.size)
    assert abs(bootstrap_se(boot) - expected) < 0.05 * expected
    lo, hi = ci_normal(boot, x.mean())
    assert math.isclose(hi - lo, 2 * stats.norm.ppf(0.975) * bootstrap_se(boot))


def test_bootstrap_of_maximum_has_a_spike():
    u = np.random.default_rng(8).random(50)
    boot = bootstrap_distribution(u, np.max, 20_000, seed=9)
    p = 1 - (1 - 1 / 50) ** 50
    assert abs(np.mean(boot == u.max()) - p) < 4 * math.sqrt(p * (1 - p) / 20_000)
    assert ci_percentile(boot)[1] < 1.0


def test_coverage_small_n_and_unknown_method():
    expo = lambda r, n: r.exponential(1.0, n)
    cov = coverage(expo, 1.0, np.mean, n=20, method="percentile", experiments=300, n_resamples=500, seed=3)
    assert 0.83 < cov < 0.95
    with pytest.raises(ValueError):
        coverage(expo, 1.0, np.mean, n=5, method="magic", experiments=1)


def test_exercise_1_se_budget():
    assert math.isclose(se_of_mean(38_700, 100), 3_870)
    assert n_for_se(38_700, 1_000) == 1_498


def test_exercise_2_distinct_fraction():
    assert math.isclose(distinct_fraction(100), 1 - 0.99 ** 100)
    assert abs(distinct_fraction(10 ** 6) - (1 - math.exp(-1))) < 1e-6
    idx = np.random.default_rng(0).integers(0, 10, (20_000, 10))
    sim = np.mean([np.unique(r).size for r in idx]) / 10
    assert abs(sim - distinct_fraction(10)) < 0.005


def test_exercise_3_paired_models():
    a, b = paired_models()
    assert a.mean() == pytest.approx(0.82) and b.mean() == pytest.approx(0.78)
    assert np.corrcoef(a, b)[0, 1] > 0.3
    diff, lo, hi = paired_difference_ci(a, b, seed=0)
    res = stats.bootstrap((a, b), lambda x, y, axis=-1: x.mean(axis=axis) - y.mean(axis=axis),
                          paired=True, vectorized=True, method="percentile", n_resamples=9999,
                          rng=np.random.default_rng(0))
    assert np.allclose((lo, hi), tuple(res.confidence_interval))
    assert lo <= diff <= hi


def test_exercise_4_coverage_n200():
    cov = coverage_n200(experiments=300, seed=11)
    se = math.sqrt(0.95 * 0.05 / 300)
    assert all(abs(c - 0.95) < 4 * se + 0.01 for c in cov.values())


def test_exercise_5_median_se():
    f = median_se_formula(100)
    sim = median_se_simulated(100, reps=4000, seed=0)
    assert abs(f - sim) / sim < 0.06


def test_exercise_6_block_bootstrap():
    r = ar1_se_comparison(seed=0)
    assert r["iid"] < 0.6 * r["true"]
    assert abs(r["block"] - r["true"]) < abs(r["iid"] - r["true"])
