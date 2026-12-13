import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from benchmark_selection import corr_matrix, simulate_scores
from criteria_solutions import (best_by_weights, detection_rate, effective_benchmarks, exercise1_auroc, exercise2_front,
                                exercise4_winner_on_front, items_needed)
from model_selection import make_catalogue


def test_exercise1_and_2():
    assert exercise1_auroc() == (0.75, 0.5)
    assert exercise2_front() == ["A", "C", "D"]


def test_effective_benchmarks():
    assert effective_benchmarks(np.ones((8, 8))) == pytest.approx(1.0)
    assert effective_benchmarks(np.eye(8)) == pytest.approx(8.0)
    assert 1.5 < effective_benchmarks(corr_matrix(simulate_scores()[0])) < 4.0


def test_weighted_winner_is_always_on_the_front():
    cat = make_catalogue()
    assert exercise4_winner_on_front(cat)
    assert best_by_weights(cat, 1, 0, 0).quality == max(m.quality for m in cat)
    assert best_by_weights(cat, 0, 1, 0).cost == min(m.cost for m in cat)


def test_items_needed_gives_about_eighty_percent_power():
    n = items_needed(0.05, 0.12)
    assert 350 < n < 450
    assert detection_rate(n, 0.05, 0.12) == pytest.approx(0.8, abs=0.08)
    assert items_needed(0.025, 0.12) == pytest.approx(4 * n, rel=0.02)
