import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from training_data_solutions import (best_threshold_by_cost, entropy_sampling, expected_cost_threshold, lf_overlap,
                                     random_oversample, weighted_reservoir)
from training_data import ABSTAIN


def test_weighted_reservoir_prefers_heavy_items():
    counts = Counter(i for s in range(2000) for i in weighted_reservoir([(0, 1.0), (1, 1.0), (2, 8.0)], 1, seed=s))
    assert counts[2] > counts[0] + counts[1]


def test_overlap():
    L = np.array([[1, 0], [ABSTAIN, 1], [1, ABSTAIN]])
    o = lf_overlap(L)
    assert o[0, 1] == 1 / 3 and o[0, 0] == 2 / 3


def test_entropy_sampling():
    proba = np.array([[0.9, 0.1], [0.5, 0.5], [0.7, 0.3]])
    assert list(entropy_sampling(proba, 2)) == [1, 2]


def test_oversample_balances():
    X = np.arange(10).reshape(-1, 1)
    y = np.array([0] * 8 + [1] * 2)
    X2, y2 = random_oversample(X, y)
    assert (y2 == 1).sum() == (y2 == 0).sum() == 8


def test_cost_thresholds():
    assert expected_cost_threshold(1, 9) == 0.1
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.9])
    assert best_threshold_by_cost(y, s, c_fp=1, c_fn=10) == 0.35
