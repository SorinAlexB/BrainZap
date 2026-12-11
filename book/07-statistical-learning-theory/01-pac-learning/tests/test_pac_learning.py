import math

import numpy as np
import pytest

from pac_learning import (agnostic_sample_size, empirical_errors, erm, exact_worst_failure,
                          failure_rate, hoeffding_bound, realizable_failure_bound,
                          realizable_sample_size, sample_thresholds, threshold_grid, true_errors)
from pac_solutions import (agnostic_epsilon, conjunction_sample_size, interval_error,
                           interval_failure_rate, max_models, realizable_epsilon,
                           tightest_interval)


def test_sample_sizes_satisfy_bounds_and_are_smallest():
    for h, eps, delta in [(1001, 0.05, 0.05), (10, 0.1, 0.01), (2**20, 0.01, 0.001)]:
        m = realizable_sample_size(h, eps, delta)
        assert h * math.exp(-eps * m) <= delta
        assert h * math.exp(-eps * (m - 1)) > delta * 0.999  # m - 1 is not enough
        ma = agnostic_sample_size(h, eps, delta)
        assert 2 * h * math.exp(-ma * eps**2 / 2) <= delta * (1 + 1e-12)
    with pytest.raises(ValueError):
        realizable_sample_size(10, 0.0, 0.1)


def test_empirical_errors_match_brute_force():
    rng = np.random.default_rng(0)
    grid = threshold_grid(50)
    for noise in (0.0, 0.3):
        x, y = sample_thresholds(40, 0.37, rng, noise)
        brute = np.mean((x[:, None] >= grid[None, :]).astype(int) != y[:, None], axis=0)
        np.testing.assert_allclose(empirical_errors(x, y, grid), brute)


def test_true_error_matches_monte_carlo():
    rng = np.random.default_rng(1)
    grid = np.array([0.1, 0.5, 0.8])
    x, y = sample_thresholds(200_000, 0.5, rng, noise=0.2)
    mc = np.mean((x[:, None] >= grid).astype(int) != y[:, None], axis=0)
    np.testing.assert_allclose(mc, true_errors(grid, 0.5, 0.2), atol=0.005)


def test_erm_is_consistent_in_realizable_case():
    rng = np.random.default_rng(2)
    grid = threshold_grid(200)
    x, y = sample_thresholds(30, grid[77], rng)
    for rule in ("first", "worst"):
        j = erm(x, y, grid, grid[77], rule)
        assert empirical_errors(x, y, grid)[j] == 0
    with pytest.raises(ValueError):
        erm(x, y, grid, grid[77], "best")


def test_simulation_matches_exact_and_respects_bound():
    for m in (20, 60):
        sim = failure_rate(m, 0.05, 1000, 0.5, trials=3000, seed=5)
        exact = exact_worst_failure(m, 0.05, 1000, 0.5)
        assert abs(sim - exact) < 4 * math.sqrt(exact * (1 - exact) / 3000) + 1e-3
    m = realizable_sample_size(1001, 0.05, 0.05)
    assert exact_worst_failure(m, 0.05, 1000, 0.5) <= 0.05
    assert exact_worst_failure(m, 0.05, 1000, 0.5) <= realizable_failure_bound(1001, 0.05, m)


def test_agnostic_bound_holds_in_simulation():
    m = agnostic_sample_size(1001, 0.1, 0.05)
    rate = failure_rate(m, 0.1, 1000, 0.5, trials=1000, seed=6, noise=0.1)
    assert rate <= 0.05


def test_hoeffding_holds_for_bernoulli_means():
    rng = np.random.default_rng(7)
    means = rng.binomial(50, 0.5, size=50_000) / 50
    for t in (0.05, 0.1, 0.2):
        assert np.mean(np.abs(means - 0.5) > t) <= hoeffding_bound(50, t)


def test_exercise_bounds():
    assert conjunction_sample_size(10, 0.1, 0.01) == 156
    assert realizable_epsilon(1001, 1000, 0.05) == pytest.approx(0.0099045, rel=1e-4)
    assert agnostic_epsilon(1001, 1000, 0.05) == pytest.approx(0.145586, rel=1e-4)
    k = max_models(10_000, 0.02, 0.05)
    assert k == 74 and 2 * k * math.exp(-2 * 10_000 * 0.02**2) <= 0.05
    assert 2 * (k + 1) * math.exp(-2 * 10_000 * 0.02**2) > 0.05


def test_interval_learner():
    x = np.array([0.1, 0.3, 0.5, 0.9])
    y = np.array([0, 1, 1, 0])
    assert tightest_interval(x, y) == (0.3, 0.5)
    assert tightest_interval(x, np.zeros(4, int)) is None
    assert interval_error((0.3, 0.5), (0.2, 0.6)) == pytest.approx(0.2)
    assert interval_error(None, (0.2, 0.6)) == pytest.approx(0.4)
    assert interval_error((0.0, 0.1), (0.5, 0.6)) == pytest.approx(0.2)
    m = math.ceil(2 / 0.1 * math.log(2 / 0.05))
    assert interval_failure_rate(m, 0.1, (0.2, 0.7), trials=1000, seed=0) <= 0.05
