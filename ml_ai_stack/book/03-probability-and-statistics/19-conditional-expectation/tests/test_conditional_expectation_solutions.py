import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from conditional_expectation_solutions import (conway_odds, coupon_collector_var, expected_duration_fair,
                                               expected_matches, penney_win_probability, wait_with_bias)
from conditional_expectation import first_step_solve


def test_matches_and_duration():
    rng = np.random.default_rng(0)
    sims = np.mean([(rng.permutation(10) == np.arange(10)).sum() for _ in range(20000)])
    assert sims == pytest.approx(expected_matches(10), abs=0.05)
    assert first_step_solve(10, 0.5)[1][4] == pytest.approx(expected_duration_fair(4, 10))


def test_penney_and_conway_agree():
    assert conway_odds("HHT", "THH") == pytest.approx(0.25)
    assert penney_win_probability("HHT", "THH", 8000) == pytest.approx(0.25, abs=0.02)


def test_coupon_var_and_bias():
    assert coupon_collector_var(1) == 0
    assert coupon_collector_var(2) == pytest.approx(2.0)
    assert wait_with_bias("HT", 0.5) == pytest.approx(4.0)
