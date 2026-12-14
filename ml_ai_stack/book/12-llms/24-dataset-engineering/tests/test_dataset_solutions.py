import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from dataset_solutions import (choose_bands, exercise1_jaccard, exercise2_s_curve, exercise5_notes,
                               expected_variance_after, majority_accuracy, simulate_majority, simulated_variance)
from minhash_lsh import lsh_match_probability, lsh_threshold


def test_exercise1_and_2():
    assert exercise1_jaccard() == (0.4, 0.4)
    r = exercise2_s_curve()
    assert r["p_0.5"] == pytest.approx(0.47, abs=0.001) and r["p_0.8"] > 0.999 and r["threshold"] == pytest.approx(0.549, abs=0.001)


def test_choose_bands_hits_the_target_and_respects_the_budget():
    b, r = choose_bands(128, 0.8)
    assert b * r <= 128 and abs(lsh_threshold(b, r) - 0.8) < 0.01
    assert lsh_match_probability(0.9, b, r) > 0.9 > lsh_match_probability(0.6, b, r) + 0.5


def test_expected_variance_matches_simulation():
    mean_var, mean_std = simulated_variance(10, 10, chains=1500)
    assert mean_var == pytest.approx(expected_variance_after(10, 10), rel=0.1)
    assert mean_std < expected_variance_after(10, 10) ** 0.5                              # Jensen


def test_majority_accuracy_enumeration_matches_formula_and_simulation():
    assert majority_accuracy(0.8, 0.8, 0.8) == pytest.approx(3 * 0.8 ** 2 - 2 * 0.8 ** 3)
    assert simulate_majority(0.95, 0.9, 0.7) == pytest.approx(majority_accuracy(0.95, 0.9, 0.7), abs=0.005)
    notes = exercise5_notes()
    assert notes["mixed"] > 0.95 and notes["best_beats_majority"] < 0.95 and notes["equal_0.8"] > 0.8
    assert majority_accuracy(0.4, 0.4, 0.4) < 0.4
