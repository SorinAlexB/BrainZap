import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from confidence_intervals import (bootstrap_percentile_interval, coverage, t_interval, wald_interval,
                                  wilson_interval, z_critical, z_interval)
from confidence_intervals_solutions import (exact_coverage, prediction_interval, sample_size_for_width,
                                            welch_diff_interval)

rng = np.random.default_rng(7)


def test_z_critical_values():
    assert z_critical(0.95) == pytest.approx(1.959964, abs=1e-6)
    assert z_critical(0.90) == pytest.approx(stats.norm.ppf(0.95))
    assert z_critical(0.99) == pytest.approx(2.575829, abs=1e-6)


def test_z_and_t_intervals_match_scipy():
    x = rng.normal(5, 2, size=12)
    lo, hi = z_interval(x, sigma=2, confidence=0.9)
    assert (lo, hi) == pytest.approx(stats.norm.interval(0.9, loc=x.mean(), scale=2 / np.sqrt(12)))
    for conf in (0.8, 0.95, 0.99):
        assert t_interval(x, conf) == pytest.approx(
            stats.t.interval(conf, df=11, loc=x.mean(), scale=stats.sem(x)))
    with pytest.raises(ValueError):
        t_interval([1.0])


@pytest.mark.parametrize("k,n", [(0, 10), (3, 10), (10, 10), (174, 200), (1, 1000)])
def test_proportion_intervals_match_statsmodels(k, n):
    assert wilson_interval(k, n) == pytest.approx(proportion_confint(k, n, method="wilson"))
    lo, hi = proportion_confint(k, n, method="normal")
    wlo, whi = wald_interval(k, n)
    assert (max(wlo, 0), min(whi, 1)) == pytest.approx((lo, hi))   # statsmodels clips to [0, 1]


def test_t_interval_coverage_is_nominal():
    cov = coverage(t_interval, lambda r: r.normal(0, 3, size=8), 0.0, n_rep=4000, seed=1)
    assert abs(cov - 0.95) < 0.015


def test_bootstrap_interval_close_to_scipy_percentile():
    x = rng.exponential(2.0, size=40)
    ours = bootstrap_percentile_interval(x, n_boot=20_000)
    res = stats.bootstrap((x,), np.mean, method="percentile", n_resamples=20_000, rng=np.random.default_rng(3))
    assert ours == pytest.approx((res.confidence_interval.low, res.confidence_interval.high), abs=0.05)
    assert ours[0] < x.mean() < ours[1]


def test_width_scales_like_one_over_sqrt_n():
    w = lambda n: np.subtract(*z_interval(np.zeros(n), sigma=1.0)[::-1])
    assert w(400) / w(100) == pytest.approx(0.5)


def test_sample_size_for_width():
    n = sample_size_for_width(sigma=10, width=2)            # (2*1.96*10/2)^2 = 384.1
    assert n == 385
    assert np.subtract(*z_interval(np.zeros(n), 10)[::-1]) <= 2
    assert np.subtract(*z_interval(np.zeros(n - 1), 10)[::-1]) > 2


def test_welch_interval_matches_scipy():
    x, y = rng.normal(0, 1, 15), rng.normal(0.5, 3, 25)
    ci = stats.ttest_ind(x, y, equal_var=False).confidence_interval(0.95)
    assert welch_diff_interval(x, y) == pytest.approx((ci.low, ci.high))


def test_exact_coverage_agrees_with_simulation_and_wilson_beats_wald():
    sim = coverage(lambda k: wald_interval(k, 20), lambda r: int(r.binomial(20, 0.1)), 0.1, n_rep=20_000)
    assert exact_coverage(wald_interval, 20, 0.1) == pytest.approx(sim, abs=0.01)
    ps = np.linspace(0.02, 0.98, 49)
    wald = np.mean([exact_coverage(wald_interval, 30, p) for p in ps])
    wil = np.mean([exact_coverage(wilson_interval, 30, p) for p in ps])
    assert wil > wald and abs(wil - 0.95) < 0.02


def test_prediction_interval_covers_new_observations():
    r = np.random.default_rng(0)
    hits = 0
    for _ in range(4000):
        d = r.normal(10, 2, size=11)
        lo, hi = prediction_interval(d[:10])
        hits += lo <= d[10] <= hi
    assert abs(hits / 4000 - 0.95) < 0.015
    x = r.normal(10, 2, size=10)
    p_lo, p_hi = prediction_interval(x)
    c_lo, c_hi = t_interval(x)
    assert p_hi - p_lo > c_hi - c_lo
