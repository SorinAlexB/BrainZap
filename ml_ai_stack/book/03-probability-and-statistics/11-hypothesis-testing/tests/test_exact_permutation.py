import numpy as np
from scipy import stats

from exact_permutation import (bootstrap_permutation_test, exact_permutation_null,
                               exact_permutation_test, n_relabelings)
from hypothesis_tests import permutation_test

X = np.array([8.1, 9.4, 7.7, 10.2, 9.9])
Y = np.array([6.9, 7.5, 8.0, 6.1, 7.2])


def test_number_of_relabelings():
    assert n_relabelings(5, 5) == 252
    assert exact_permutation_null(X, Y).size == 252


def test_null_is_symmetric_and_contains_observed():
    null = exact_permutation_null(X, Y)
    assert abs(null.mean()) < 1e-12
    assert np.isclose(null, X.mean() - Y.mean()).any()


def test_exact_p_matches_scipy():
    _, p = exact_permutation_test(X, Y)
    ref = stats.permutation_test((X, Y), lambda a, b: a.mean() - b.mean(), permutation_type="independent",
                                 n_resamples=np.inf, alternative="two-sided")
    assert abs(p - ref.pvalue) < 1e-12


def test_random_shuffles_converge_to_exact():
    _, p_exact = exact_permutation_test(X, Y)
    _, p_rand = permutation_test(X, Y, n_perm=20_000, seed=0)
    assert abs(p_rand - p_exact) < 0.01


def test_exact_test_controls_alpha():
    rng = np.random.default_rng(0)
    p = np.array([exact_permutation_test(rng.normal(size=5), rng.normal(size=5))[1] for _ in range(1000)])
    assert np.mean(p <= 0.05) <= 0.05 + 0.02
    assert p.min() >= 2 / 252 - 1e-12


def test_bootstrap_permutation_close_to_exact_for_big_gap():
    _, p_boot = bootstrap_permutation_test(X, Y, n_boot=20_000, seed=1)
    assert 0.0 < p_boot < 0.2
    z = np.zeros(8)
    assert bootstrap_permutation_test(z, z + 1e-9, n_boot=500)[1] <= 1.0
