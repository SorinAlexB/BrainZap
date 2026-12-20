import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from rl_traces_solutions import dutch_td_lambda, fourier_features, lambda_weights, lstd, polynomial_features
from rl_traces import big_walk_episode, big_walk_true_values, td_lambda


def test_lambda_weights_sum_to_one():
    for lam in [0.0, 0.5, 0.9, 1.0]:
        assert lambda_weights(lam, 12).sum() == pytest.approx(1.0)


def test_dutch_traces_stable():
    assert dutch_td_lambda(0.95, 0.6) < 0.6


def test_features():
    assert polynomial_features(500, order=2) == pytest.approx([1, 0.5, 0.25])
    assert fourier_features(0, order=3) == pytest.approx([1, 1, 1, 1])


def test_lstd_fourier_fits_big_walk():
    rng = np.random.default_rng(0)
    eps = [big_walk_episode(rng) for _ in range(800)]
    w = lstd(fourier_features, eps)
    true = big_walk_true_values()
    est = np.array([w @ fourier_features(s) for s in range(1, 1001)])
    assert np.sqrt(np.mean((est - true[1:]) ** 2)) < 0.1
