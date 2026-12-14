import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

from random_variables import (cdf_from_pmf, conditional_pmf, dkw_epsilon, ecdf, ecdf_eval,
                              exponential_inverse_cdf, histogram_density, inverse_transform_sample,
                              joint_pmf, ks_distance, marginal, pmf_of, sample_discrete)
from random_variables_solutions import (chi2_1_cdf, chi2_1_pdf, dkw_coverage, exponential_quantile,
                                        max_formula, max_of_two_dice, sample_geometric,
                                        sample_pareto)

TWO = list(itertools.product(range(1, 7), repeat=2))


def test_pmf_and_cdf_of_dice_total():
    pmf = pmf_of(TWO, sum)
    assert sum(pmf.values()) == 1
    assert pmf[7] == Fraction(1, 6)
    assert cdf_from_pmf(pmf, 7) == Fraction(21, 36)
    assert cdf_from_pmf(pmf, 1.5) == 0 and cdf_from_pmf(pmf, 100) == 1


def test_joint_marginal_conditional():
    j = joint_pmf(TWO, lambda w: w[0], sum)
    assert marginal(j, 0) == {k: Fraction(1, 6) for k in range(1, 7)}
    assert marginal(j, 1) == pmf_of(TWO, sum)
    cond = conditional_pmf(j, 8)
    assert cond == {k: Fraction(1, 5) for k in range(2, 7)}
    with pytest.raises(ValueError):
        conditional_pmf(j, 13)


def test_exponential_inverse_matches_scipy_ppf():
    u = np.linspace(0.001, 0.999, 101)
    for rate in [0.5, 2.0, 10.0]:
        assert np.allclose(exponential_inverse_cdf(u, rate), stats.expon(scale=1 / rate).ppf(u))


def test_inverse_transform_samples_pass_ks():
    x = inverse_transform_sample(lambda u: exponential_inverse_cdf(u, 2.0), 20_000, seed=3)
    d = ks_distance(x, stats.expon(scale=0.5).cdf)
    assert d < dkw_epsilon(20_000, 0.001)
    assert abs(x.mean() - 0.5) < 4 * 0.5 / math.sqrt(20_000)


def test_ks_distance_matches_scipy():
    rng = np.random.default_rng(0)
    for dist in [stats.norm(), stats.expon(), stats.uniform()]:
        x = dist.rvs(size=500, random_state=rng)
        assert math.isclose(ks_distance(x, dist.cdf), stats.kstest(x, dist.cdf).statistic, rel_tol=1e-12)


def test_ecdf_matches_scipy_and_handles_ties():
    values, f = ecdf([0.3, 0.1, 0.3, 2.0])
    assert np.allclose(values, [0.1, 0.3, 2.0]) and np.allclose(f, [0.25, 0.75, 1.0])
    rng = np.random.default_rng(1)
    data = rng.integers(0, 10, 300).astype(float)
    pts = np.linspace(-1, 11, 50)
    assert np.allclose(ecdf_eval(data, pts), stats.ecdf(data).cdf.evaluate(pts))
    with pytest.raises(ValueError):
        ecdf([])


def test_sample_discrete_frequencies_and_validation():
    probs = [0.1, 0.1, 0.1, 0.1, 0.1, 0.5]
    rolls = sample_discrete([1, 2, 3, 4, 5, 6], probs, 200_000, seed=5)
    freq = np.bincount(rolls, minlength=7)[1:] / rolls.size
    se = np.sqrt(np.array(probs) * (1 - np.array(probs)) / rolls.size)
    assert np.all(np.abs(freq - probs) < 4 * se)
    with pytest.raises(ValueError):
        sample_discrete([1, 2], [0.5, 0.6], 10)
    # matches numpy's weighted choice exactly for the same seed
    assert np.array_equal(rolls, np.random.default_rng(5).choice([1, 2, 3, 4, 5, 6], 200_000, p=probs))


def test_histogram_density_integrates_to_one():
    x = np.random.default_rng(2).random(10_000)
    dens, edges = histogram_density(x, 20, 0, 1)
    assert math.isclose((dens * np.diff(edges)).sum(), 1.0)


def test_square_of_uniform_has_sqrt_cdf():
    y = np.random.default_rng(4).random(50_000) ** 2
    assert ks_distance(y, np.sqrt) < dkw_epsilon(50_000, 0.001)
    assert ks_distance(y, lambda t: t) > 0.2


def test_exercise_1_max():
    pmf = max_of_two_dice()
    assert all(pmf[m] == max_formula(m) for m in range(1, 7))
    assert all(sum(pmf[k] for k in range(1, m + 1)) == Fraction(m, 6) ** 2 for m in range(1, 7))


def test_exercise_2_quantiles():
    d = stats.expon(scale=0.5)
    assert math.isclose(exponential_quantile(0.5, 2), d.median())
    assert math.isclose(exponential_quantile(0.9, 2), d.ppf(0.9))
    assert math.isclose(exponential_quantile(0.5, 2), math.log(2) / 2)


def test_exercise_3_pareto():
    x = sample_pareto(3.0, 100_000, seed=0)
    assert x.min() >= 1
    assert ks_distance(x, stats.pareto(b=3).cdf) < dkw_epsilon(100_000, 0.001)


def test_exercise_4_geometric():
    k = sample_geometric(0.3, 200_000, seed=1)
    assert k.min() >= 1
    for v in range(1, 8):
        p = stats.geom.pmf(v, 0.3)
        assert abs((k == v).mean() - p) < 4 * math.sqrt(p * (1 - p) / k.size)


def test_exercise_5_chi_square():
    y = np.linspace(0.01, 10, 200)
    assert np.allclose(chi2_1_cdf(y), stats.chi2(df=1).cdf(y))
    assert np.allclose(chi2_1_pdf(y), stats.chi2(df=1).pdf(y))
    z = np.random.default_rng(6).standard_normal(50_000)
    assert ks_distance(z ** 2, chi2_1_cdf) < dkw_epsilon(50_000, 0.001)


def test_exercise_6_dkw_coverage():
    cov = dkw_coverage(n=200, n_samples=2_000, seed=0)
    expected = 1 - stats.kstwo.sf(dkw_epsilon(200), 200)   # about 0.953
    assert abs(cov - expected) < 4 * math.sqrt(expected * (1 - expected) / 2_000)
    assert cov <= 1.0


def test_monotone_transform_density_increasing_and_decreasing():
    from scipy import stats as st
    from random_variables import density_of_monotone_transform
    f = density_of_monotone_transform(st.norm.pdf, np.log, lambda y: 1 / y)
    y = np.array([0.2, 1.0, 3.0])
    assert np.allclose(f(y), st.lognorm(1).pdf(y))
    g = density_of_monotone_transform(lambda t: ((t >= 1) & (t <= 2)) * 1.0, lambda y: 1 / y, lambda y: -1 / y**2)
    assert np.allclose(g(np.array([0.6, 0.9])), [1 / 0.36, 1 / 0.81])
    ys = np.linspace(0.5, 1, 100001)
    assert np.trapezoid(g(ys), ys) == pytest.approx(1.0, abs=1e-6)


def test_transformed_density_integrates_to_one_and_matches_histogram():
    from scipy import stats as st
    from random_variables import density_of_monotone_transform, ks_distance
    f = density_of_monotone_transform(st.norm.pdf, np.log, lambda y: 1 / y)
    ys = np.linspace(1e-6, 60, 600001)
    assert np.trapezoid(f(ys), ys) == pytest.approx(1.0, abs=1e-4)
    sample = np.exp(np.random.default_rng(0).normal(size=50_000))
    assert ks_distance(sample, st.lognorm(1).cdf) < 0.01


def test_probability_integral_transform_is_uniform_and_makes_null_pvalues_uniform():
    from scipy import stats as st
    from random_variables import ks_distance, probability_integral_transform
    r = np.random.default_rng(1)
    x = r.standard_t(5, size=50_000)
    u = probability_integral_transform(x, st.t(5).cdf)
    assert ks_distance(u, lambda t: np.clip(t, 0, 1)) < 0.01
    z = np.sqrt(30) * r.normal(size=(20_000, 30)).mean(axis=1)
    p = 2 * (1 - st.norm.cdf(np.abs(z)))
    assert ks_distance(p, lambda t: np.clip(t, 0, 1)) < 0.012
    assert abs((p < 0.05).mean() - 0.05) < 0.005


def test_linear_gaussian_change_of_variables_matches_scipy():
    from scipy import stats as st
    from random_variables import density_after_affine_map
    r = np.random.default_rng(2)
    mu = r.normal(size=3)
    M = r.normal(size=(3, 3))
    Sigma = M @ M.T + np.eye(3)
    A, b = r.normal(size=(3, 3)), r.normal(size=3)
    f_y = density_after_affine_map(lambda t: st.multivariate_normal(mu, Sigma).pdf(t), A, b)
    pts = r.normal(size=(20, 3))
    assert np.allclose(f_y(pts), st.multivariate_normal(A @ mu + b, A @ Sigma @ A.T).pdf(pts))


def test_polar_coordinates_give_rayleigh_radius_and_uniform_angle():
    from random_variables import ks_distance
    r = np.random.default_rng(3)
    xy = r.normal(size=(100_000, 2))
    radius = np.hypot(xy[:, 0], xy[:, 1])
    angle = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2 * np.pi)
    assert ks_distance(radius, lambda t: 1 - np.exp(-t**2 / 2)) < 0.006
    assert ks_distance(angle, lambda t: np.clip(t / (2 * np.pi), 0, 1)) < 0.006
