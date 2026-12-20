import numpy as np
import pytest

from conditional_expectation import (conditional_mean_by_group, coupon_collector_mean, expected_distinct,
                                     expected_wait_pattern, first_step_solve, mse, random_sum, random_sum_moments,
                                     ruin_probability, simulate_distinct, simulate_ruin, simulate_wait, two_dice)


def test_conditional_mean_is_best_predictor():
    x, y = two_dice(50000, seed=1)
    g = conditional_mean_by_group(x, y)
    assert all(abs(g[v] - (v + 3.5)) < 0.1 for v in range(1, 7))
    pred = np.vectorize(g.get)(x)
    assert mse(pred, y) < mse(pred + 0.3, y) and mse(pred, y) < mse(x * 1.0 + 3.0, y)


def test_random_sum_moments():
    s = random_sum(100000, 3, 5, 2, seed=2)
    m, v = random_sum_moments(3, 5, 2)
    assert s.mean() == pytest.approx(m, rel=0.02) and s.var() == pytest.approx(v, rel=0.03)


def test_ruin_formula_matches_linear_system():
    for p in [0.3, 0.5, 0.6]:
        w, d = first_step_solve(12, p)
        assert np.allclose(w, [ruin_probability(i, 12, p) for i in range(13)])
    w, d = first_step_solve(10, 0.5)
    assert d[3] == pytest.approx(21.0)


def test_ruin_simulation():
    pw, _ = simulate_ruin(3, 6, 0.5, n_sims=4000, seed=3)
    assert pw == pytest.approx(0.5, abs=0.03)


def test_pattern_waits():
    assert expected_wait_pattern("HT") == pytest.approx(4.0)
    assert expected_wait_pattern("HH") == pytest.approx(6.0)
    assert expected_wait_pattern("HHH") == pytest.approx(14.0)
    assert expected_wait_pattern("H", 0.25) == pytest.approx(4.0)
    assert simulate_wait("HH", 3000, seed=4) == pytest.approx(6.0, rel=0.06)


def test_indicators():
    assert coupon_collector_mean(1) == 1 and coupon_collector_mean(2) == 3
    assert expected_distinct(10, 1) == pytest.approx(1.0)
    assert simulate_distinct(50, 20, 3000) == pytest.approx(expected_distinct(50, 20), rel=0.02)
