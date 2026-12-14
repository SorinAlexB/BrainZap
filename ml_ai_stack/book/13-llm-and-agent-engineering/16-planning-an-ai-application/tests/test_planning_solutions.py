import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from app_planning_solutions import (count_failures, exercise1_promote, exercise2_rounds,
                                exercise4_base_on_format, exercise5_plateau, plateau_accuracy, rounds_table)


def test_exercise1():
    r = exercise1_promote()
    assert r["by_estimate"] == "run" and r["by_bound"] == "walk" and 0.78 < r["interval"][0] < 0.80
    assert 45 <= r["n_for_0.80"] <= 65


def test_exercise2_and_3():
    assert exercise2_rounds() == (4, 8)
    rows = rounds_table(0.7, [0.8, 0.9, 0.95, 0.99], 0.25)
    assert [r[1] for r in rows] == sorted(r[1] for r in rows)
    assert rows[-1][2] > rows[0][2]



def test_exercise4():
    c = exercise4_base_on_format()
    assert c == {"behaviour": 8} and count_failures(["x"], ["x"])[None] == 1


def test_exercise5_plateau_is_below_one_and_matches_iteration():
    p = exercise5_plateau()
    assert 0.95 < p < 0.97
    assert plateau_accuracy(0.8, 0.3, 0.8, terms=50) == pytest.approx(p, abs=1e-6)
    assert plateau_accuracy(0.8, 0.3, 0.5) < plateau_accuracy(0.8, 0.3, 0.8) < 0.99
