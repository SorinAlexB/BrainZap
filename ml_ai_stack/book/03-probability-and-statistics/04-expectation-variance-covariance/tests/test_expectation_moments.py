import itertools
import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.datasets import load_iris

from expectation_moments import (correlation_joint, correlation_matrix, covariance_joint,
                                 covariance_matrix, expectation, mean_vector, naive_variance,
                                 variance, welford)
from expectation_moments_solutions import (correlation_after_units, covariance_rank,
                                           expected_matching_pairs, merge,
                                           simulate_fixed_points, simulate_matching_pairs,
                                           summarize, total_of_dice_pmf, var_total_and_mean)

DIE = {k: Fraction(1, 6) for k in range(1, 7)}
IRIS = load_iris().data


def test_die_moments_exact_and_scipy():
    assert expectation(DIE) == Fraction(7, 2)
    assert variance(DIE) == Fraction(35, 12)
    rv = stats.rv_discrete(values=(np.arange(1, 7), np.full(6, 1 / 6)))
    assert math.isclose(float(variance(DIE)), rv.var())
    assert math.isclose(float(expectation(DIE, lambda x: Fraction(1, x))), rv.expect(lambda k: 1 / k))


def test_linearity_and_covariance_of_dependent_variables():
    joint = {}
    for a, b in itertools.product(range(1, 7), repeat=2):
        joint[(a, a + b)] = joint.get((a, a + b), 0) + Fraction(1, 36)
    assert covariance_joint(joint) == Fraction(35, 12)
    assert math.isclose(correlation_joint(joint), 1 / math.sqrt(2))
    assert sum(s * p for (_, s), p in joint.items()) == 7


def test_uncorrelated_but_dependent():
    joint = {(x, x * x): Fraction(1, 3) for x in (-1, 0, 1)}
    assert covariance_joint(joint) == 0


def test_covariance_matrix_matches_numpy_and_pandas():
    S = covariance_matrix(IRIS)
    assert np.allclose(S, np.cov(IRIS, rowvar=False))
    assert np.allclose(covariance_matrix(IRIS, ddof=0), np.cov(IRIS, rowvar=False, ddof=0))
    assert np.allclose(S, pd.DataFrame(IRIS).cov().to_numpy())
    assert np.allclose(mean_vector(IRIS), IRIS.mean(axis=0))
    assert np.allclose(correlation_matrix(IRIS), np.corrcoef(IRIS, rowvar=False))
    r = stats.pearsonr(IRIS[:, 0], IRIS[:, 2]).statistic
    assert math.isclose(correlation_matrix(IRIS)[0, 2], r)


def test_covariance_matrix_is_psd_and_transforms():
    S = covariance_matrix(IRIS)
    assert np.allclose(S, S.T)
    assert np.linalg.eigvalsh(S).min() >= -1e-12
    A = np.random.default_rng(0).normal(size=(3, 4))
    assert np.allclose(covariance_matrix(IRIS @ A.T), A @ S @ A.T)


def test_covariance_matrix_input_validation():
    with pytest.raises(ValueError):
        covariance_matrix(np.ones(5))
    with pytest.raises(ValueError):
        covariance_matrix(np.ones((1, 3)))


def test_bessel_correction_by_simulation():
    rng = np.random.default_rng(1)
    s = rng.normal(0, 2, size=(100_000, 5))
    v1 = s.var(axis=1, ddof=1)
    v0 = s.var(axis=1, ddof=0)
    se = v1.std() / math.sqrt(v1.size)
    assert abs(v1.mean() - 4) < 4 * se
    assert abs(v0.mean() - 3.2) < 4 * se


def test_welford_stable_naive_not():
    rng = np.random.default_rng(2)
    data = 1e9 + rng.normal(0, 1, 50_000)
    m, v = welford(data)
    assert math.isclose(v, np.var(data), rel_tol=1e-6)
    assert math.isclose(m, np.mean(data), rel_tol=1e-12)
    assert abs(naive_variance(data) - np.var(data)) > 1.0
    small = rng.normal(5, 3, 1_000)
    assert math.isclose(welford(small, ddof=1)[1], np.var(small, ddof=1))
    assert math.isclose(naive_variance(small, ddof=1), np.var(small, ddof=1), rel_tol=1e-9)
    with pytest.raises(ValueError):
        welford([1.0], ddof=1)


def test_exercise_1_expected_pairs():
    e = expected_matching_pairs(23)
    assert math.isclose(e, 253 / 365)
    sim = simulate_matching_pairs(23, 20_000, seed=0)
    # Var of the count is about E (rare, nearly independent matches): generous bound
    assert abs(sim - e) < 4 * math.sqrt(1.0 / 20_000)


def test_exercise_2_dice_sum_variance():
    pmf = total_of_dice_pmf(3)
    assert sum(pmf.values()) == 1
    vt, vm = var_total_and_mean(3)
    assert variance(pmf) == vt == Fraction(35, 4)
    mean_pmf = {s / 3: p for s, p in pmf.items()}
    assert math.isclose(float(variance(mean_pmf)), float(vm))


def test_exercise_3_fixed_points():
    m, v = simulate_fixed_points(10, 100_000, seed=0)
    assert abs(m - 1) < 4 * math.sqrt(1 / 100_000)
    assert abs(v - 1) < 0.03


def test_exercise_4_units():
    x, y = IRIS[:, 0], IRIS[:, 2]
    r = np.corrcoef(x, y)[0, 1]
    assert math.isclose(correlation_after_units(x, y, 1 / 2.54, 0, 1 / 2.54, 0), r)
    assert math.isclose(correlation_after_units(x, y, -1, 3, 1 / 2.54, 0), -r)


def test_exercise_5_merge():
    rng = np.random.default_rng(3)
    a, b = rng.normal(10, 2, 300), rng.normal(-5, 1, 700)
    n, m, m2 = merge(summarize(a), summarize(b))
    allx = np.concatenate([a, b])
    assert n == 1000
    assert math.isclose(m, allx.mean())
    assert math.isclose(m2 / n, np.var(allx))
    assert merge((0, 0.0, 0.0), (0, 0.0, 0.0)) == (0, 0.0, 0.0)


def test_exercise_6_rank():
    assert covariance_rank(3, 5) == 2
    assert covariance_rank(50, 5) == 5


def test_pairwise_variance_equals_np_var():
    from expectation_moments import pairwise_variance
    r = np.random.default_rng(0)
    for n in (2, 7, 100):
        x = r.normal(size=n) * 3 + 5
        assert pairwise_variance(x) == pytest.approx(np.var(x))
    assert pairwise_variance([4.0, 4.0, 4.0]) == 0.0


def test_correlation_is_the_cosine_of_centred_vectors_and_cov_is_an_inner_product():
    from expectation_moments import cov_inner
    r = np.random.default_rng(1)
    x = r.normal(size=300)
    y = 0.5 * x + r.normal(size=300)
    xc, yc = x - x.mean(), y - y.mean()
    assert np.corrcoef(x, y)[0, 1] == pytest.approx(xc @ yc / (np.linalg.norm(xc) * np.linalg.norm(yc)))
    assert cov_inner(x, y) == pytest.approx(np.cov(x, y)[0, 1])
    assert cov_inner(x, x) == pytest.approx(np.var(x, ddof=1))
    # law of cosines, and Pythagoras for orthogonal (uncorrelated) centred vectors
    assert np.var(x + y, ddof=1) == pytest.approx(np.var(x, ddof=1) + np.var(y, ddof=1) + 2 * cov_inner(x, y))
    z = yc - (xc @ yc) / (xc @ xc) * xc                    # make z orthogonal to x
    assert cov_inner(xc, z) == pytest.approx(0, abs=1e-10)
    assert np.var(xc + z, ddof=1) == pytest.approx(np.var(xc, ddof=1) + np.var(z, ddof=1))


def test_cross_covariance_is_sigma_A_transpose():
    r = np.random.default_rng(2)
    M = r.normal(size=(3, 3))
    Sigma = M @ M.T + np.eye(3)
    A, b = r.normal(size=(2, 3)), r.normal(size=2)
    x = r.multivariate_normal(np.zeros(3), Sigma, size=500_000)
    y = x @ A.T + b
    cross = (x - x.mean(0)).T @ (y - y.mean(0)) / len(x)
    assert np.allclose(cross, Sigma @ A.T, atol=0.05)


def test_total_variance_decomposition_matches_simulation_and_is_additive():
    from expectation_moments import total_variance_decomposition
    w, m, v = [0.2, 0.5, 0.3], [-1.0, 0.0, 4.0], [1.0, 0.25, 2.0]
    within, between, total = total_variance_decomposition(w, m, v)
    assert total == pytest.approx(within + between)
    r = np.random.default_rng(3)
    z = r.choice(3, size=600_000, p=w)
    x = r.normal(np.array(m)[z], np.sqrt(np.array(v))[z])
    assert x.var() == pytest.approx(total, rel=0.01)
    # within-group variance alone underestimates the total when the means differ
    assert within < total
    # identical means: the between term vanishes
    assert total_variance_decomposition(w, [2.0, 2.0, 2.0], v)[1] == pytest.approx(0)
