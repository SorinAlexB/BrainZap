import numpy as np
import pytest

from survival_scratch import breslow_baseline, kaplan_meier, simulate_censored_exponential, simulate_clinic
from survival_solutions import (cox_three_tests, exponential_rate_ci, informative_median_bias, km_steps,
                                loglog_gap, nelson_aalen)


def test_km_steps_hand_example():
    y = [2, 3, 3, 5, 8, 9]
    d = [1, 1, 0, 1, 0, 1]
    steps = km_steps(y, d)
    assert [s[:3] for s in steps] == [(2.0, 6, 1), (3.0, 5, 1), (5.0, 3, 1), (9.0, 1, 1)]
    assert [round(s[3], 4) for s in steps] == [0.8333, 0.6667, 0.4444, 0.0]
    assert np.allclose(kaplan_meier(np.array(y, float), np.array(d)).surv, [s[3] for s in steps])


def test_exponential_ci_has_roughly_nominal_coverage():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(400):
        y, d = simulate_censored_exponential(150, 0.1, 0.05, rng)
        _, lo, hi = exponential_rate_ci(y, d)
        hits += lo <= 0.1 <= hi
    assert 0.92 <= hits / 400 <= 0.98


def test_three_tests_agree_in_a_large_sample():
    d = simulate_clinic(800, np.random.default_rng(1))
    X = np.column_stack([d["stage"], d["age"] - 60, d["treat"]]).astype(float)
    wald, lr, score = cox_three_tests(X, d["y"], d["delta"], j=0)
    assert wald > 50 and abs(wald - lr) / lr < 0.3 and abs(score - lr) / lr < 0.3
    w2, l2, s2 = cox_three_tests(X, d["y"], d["delta"], j=2)
    assert 0.5 * l2 < w2 < 2 * l2 and 0.5 * l2 < s2 < 2 * l2


def test_loglog_gap_is_flat_under_ph():
    rng = np.random.default_rng(2)
    n = 3000
    g = rng.integers(0, 2, n)
    T = 10 * (-np.log(rng.uniform(size=n)) * np.exp(-0.8 * g)) ** (1 / 1.5)
    C = rng.uniform(5, 40, n)
    gap = loglog_gap(np.minimum(T, C), (T <= C).astype(int), g, np.array([3.0, 6.0, 9.0]))
    assert np.all(np.abs(gap - 0.8) < 0.25)


def test_nelson_aalen_equals_breslow_without_covariates():
    d = simulate_clinic(300, np.random.default_rng(3))
    t1, H1 = nelson_aalen(d["y"], d["delta"])
    t2, H2 = breslow_baseline(np.zeros(1), np.zeros((300, 1)), d["y"], d["delta"])
    assert np.allclose(t1, t2) and np.allclose(H1, H2)
    km = kaplan_meier(d["y"], d["delta"]).surv
    assert np.max(np.abs(np.exp(-H1) - km)) < 0.02


def test_informative_dropout_inflates_the_median():
    true0, km0 = informative_median_bias(0.0)
    true5, km5 = informative_median_bias(0.5)
    assert km0 == pytest.approx(true0, rel=0.1) and km5 > 1.5 * true5
