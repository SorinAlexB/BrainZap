import math

import numpy as np
from scipy import stats

from tail_models import (plotting_positions, poisson_rate_interval, poisson_rate_upper,
                         poisson_rates_not_rejected, qq_correlation, qq_normal,
                         tail_probability_ratio, weibull_cdf, weibull_hazard, weibull_mean,
                         weibull_pdf, weibull_sample)


def test_weibull_matches_scipy():
    t = np.linspace(0.1, 90, 40)
    ref = stats.weibull_min(c=2.5, scale=30)
    assert np.allclose(weibull_pdf(t, 2.5, 30), ref.pdf(t))
    assert np.allclose(weibull_cdf(t, 2.5, 30), ref.cdf(t))
    assert math.isclose(weibull_mean(2.5, 30), ref.mean())


def test_weibull_beta_one_is_exponential():
    t = np.linspace(0.0, 50, 30)
    assert np.allclose(weibull_hazard(t, 1.0, 20.0), 1 / 20.0)
    assert np.allclose(weibull_cdf(t, 1.0, 20.0), 1 - np.exp(-t / 20.0))


def test_weibull_hazard_shapes():
    t = np.array([1.0, 5.0, 20.0])
    assert np.all(np.diff(weibull_hazard(t, 2.0, 10.0)) > 0)
    assert np.all(np.diff(weibull_hazard(t, 0.5, 10.0)) < 0)


def test_fraction_failed_by_eta_is_63_percent():
    for beta in (0.7, 1.0, 3.0):
        assert math.isclose(float(weibull_cdf(10.0, beta, 10.0)), 1 - math.exp(-1))
    data = weibull_sample(100_000, 1.8, 40.0, seed=3)
    assert abs(np.mean(data <= 40.0) - 0.632) < 0.01


def test_weibull_fit_recovers_parameters():
    data = weibull_sample(5000, 1.8, 40.0, seed=1)
    c, loc, scale = stats.weibull_min.fit(data, floc=0)
    assert loc == 0
    assert abs(c - 1.8) / 1.8 < 0.05 and abs(scale - 40.0) / 40.0 < 0.05


def test_qq_quantiles_equal_probplot():
    x = np.random.default_rng(0).normal(size=57)
    th, z = qq_normal(x, kind="filliben")
    (osm, osr), _ = stats.probplot(x)
    assert np.allclose(th, osm)
    assert np.allclose(z, (osr - x.mean()) / x.std(ddof=1))
    assert np.corrcoef(qq_normal(x)[0], th)[0, 1] > 0.999
    assert np.all(np.diff(plotting_positions(10)) > 0)


def test_qq_correlation_separates_heavy_tails():
    rng = np.random.default_rng(0)
    r_norm = qq_correlation(rng.normal(size=2000))
    r_t3 = qq_correlation(rng.standard_t(3, size=2000))
    r_ln = qq_correlation(rng.lognormal(size=2000))
    assert r_norm > 0.99
    assert r_t3 < r_norm - 0.05 and r_ln < r_t3


def test_tail_ratio_at_four_sigma():
    assert tail_probability_ratio(4.0, 3.0) > 10
    assert math.isclose(tail_probability_ratio(1e-9, 50.0), 1.0, rel_tol=1e-3)


def test_poisson_rate_upper_zero_events():
    assert round(poisson_rate_upper(0, 20.0), 4) == 0.1498
    assert math.isclose(poisson_rate_upper(0, 1.0, 0.95), -math.log(0.05))
    assert math.isclose(poisson_rate_upper(4, 10.0, 0.9), stats.chi2.ppf(0.9, 10) / 20.0)


def test_poisson_rate_upper_coverage():
    rng = np.random.default_rng(0)
    lam, T = 0.5, 10.0
    k = rng.poisson(lam * T, size=20_000)
    covered = np.mean(lam <= stats.chi2.ppf(0.95, 2 * k + 2) / (2 * T))
    assert covered >= 0.95


def test_scan_matches_exact_bound_and_interval():
    grid = np.linspace(0.001, 1.0, 20_000)
    ok = poisson_rates_not_rejected(2, 20.0, grid)
    assert abs(ok.max() - poisson_rate_upper(2, 20.0)) < 1e-3
    lo, hi = poisson_rate_interval(5, 30.0)
    assert lo < 5 / 30 < hi
