import numpy as np
import pytest
from scipy.stats import binomtest, norm
from statsmodels.stats.proportion import proportion_confint

from paperstats import (mcnemar_exact, mean_ci_t, outcomes_from_counts, outline,
                        paired_bootstrap_diff, required_test_size, wilson_interval)
from paperstats_solutions import (best_of_k_closed_form, best_of_k_inflation, best_of_k_simulation, mcnemar_from_arrays,
                                  reported_ci, wilson_coverage)


@pytest.mark.parametrize("k,n", [(0, 10), (3, 10), (918, 1000), (10, 10)])
def test_wilson_matches_statsmodels(k, n):
    lo, hi = wilson_interval(k, n, z=float(norm.ppf(0.975)))
    ref = proportion_confint(k, n, alpha=0.05, method="wilson")
    assert lo == pytest.approx(ref[0], abs=1e-9) and hi == pytest.approx(ref[1], abs=1e-9)
    assert 0 <= lo and hi <= 1 and lo - 1e-12 <= k / n <= hi + 1e-12


def test_wilson_rejects_bad_input():
    with pytest.raises(ValueError):
        wilson_interval(5, 0)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


@pytest.mark.parametrize("b,c", [(60, 72), (250, 310), (5, 5), (0, 9)])
def test_mcnemar_matches_scipy(b, c):
    assert mcnemar_exact(b, c) == pytest.approx(binomtest(min(b, c), b + c, 0.5).pvalue)


def test_mcnemar_no_disagreements_and_symmetry():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(7, 20) == mcnemar_exact(20, 7)


def test_bootstrap_interval_contains_observed_and_is_deterministic():
    a, b = outcomes_from_counts(1764, 60, 72, 104)
    d, lo, hi = paired_bootstrap_diff(b, a, seed=1)
    assert d == pytest.approx(0.006) and lo < d < hi
    assert paired_bootstrap_diff(b, a, seed=1) == (d, lo, hi)
    assert lo < 0 < hi


def test_bootstrap_no_difference():
    a = np.array([1, 0, 1, 1, 0, 1], dtype=bool)
    d, lo, hi = paired_bootstrap_diff(a, a)
    assert d == lo == hi == 0.0


def test_bootstrap_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        paired_bootstrap_diff(np.ones(3), np.ones(4))


def test_mean_ci_t_known_values():
    m, lo, hi = mean_ci_t(np.array([1.0, 2.0, 3.0]))
    assert m == 2.0 and lo == pytest.approx(2 - 4.302652729911275 / np.sqrt(3))
    assert hi == pytest.approx(2 + 4.302652729911275 / np.sqrt(3))
    with pytest.raises(ValueError):
        mean_ci_t(np.array([1.0]))


def test_required_test_size():
    assert required_test_size(0.5, 0.05) == 385
    assert required_test_size(0.9, 0.005) > required_test_size(0.9, 0.01)


def test_outcomes_from_counts():
    a, b = outcomes_from_counts(3, 2, 1, 4)
    assert a.sum() == 5 and b.sum() == 4 and len(a) == 10


def test_outline_extracts_numbered_headings():
    text = "Abstract\nWe study things.\n1 Introduction\nSome text here.\n3.2. Training details\n4 We found that x.\n5 Results\n"
    assert outline(text) == [("1", "Introduction"), ("3.2", "Training details"), ("5", "Results")]


def test_solution_reported_ci_and_arrays():
    lo, hi = reported_ci(91.8, 10000)
    assert lo == pytest.approx(91.246, abs=0.01) and hi == pytest.approx(92.32, abs=0.01)
    a, b = outcomes_from_counts(8870, 250, 310, 570)
    assert mcnemar_from_arrays(a, b) == pytest.approx(mcnemar_exact(250, 310))


def test_solution_coverage_near_nominal():
    assert 0.92 <= wilson_coverage(0.9, 200, trials=1500) <= 0.98


def test_solution_best_of_k_grows_with_k():
    g1, g5, g20 = (best_of_k_inflation(k) for k in (1, 5, 20))
    assert abs(g1) < 0.05 and g1 < g5 < g20
    assert g5 == pytest.approx(0.5 * 1.163, abs=0.05)


def test_solution_best_of_k_simulation_matches_closed_form():
    for k in (1, 3, 5, 20):
        assert best_of_k_simulation(k) == pytest.approx(best_of_k_closed_form(k), abs=0.02)
    assert best_of_k_closed_form(5) == pytest.approx(0.5 * 1.16296, abs=1e-4)


@pytest.mark.parametrize("n", [20, 2000])
def test_solution_wilson_coverage_both_sizes_for_exercise_4(n):
    assert wilson_coverage(0.9, n, trials=2000) == pytest.approx(0.955, abs=0.015)
