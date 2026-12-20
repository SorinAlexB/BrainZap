import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from continual_solutions import balanced_interleave_credit, best_interval, epsilon_greedy, peeking_false_positive_rate
from continual import route_traffic


def test_best_interval_tradeoff():
    curve = [(1, 0.90), (7, 0.84), (21, 0.72)]
    assert best_interval(curve, value_per_point=100, cost_per_retrain=1) == 1
    assert best_interval(curve, value_per_point=0.01, cost_per_retrain=1000) == 30


def test_peeking_inflates_false_positives():
    once = peeking_false_positive_rate(4000, 1, sims=300)
    many = peeking_false_positive_rate(4000, 10, sims=300)
    assert once < 0.09 and many > once + 0.05


def test_balanced_credit():
    a, b = [1, 2, 3, 4], [3, 1, 2, 4]
    assert balanced_interleave_credit(a, b, [3]) == 1
    assert balanced_interleave_credit(a, b, []) == 0


def test_epsilon_greedy_between_split_and_thompson():
    eg = epsilon_greedy([0.05, 0.08], 8000)
    ab, _ = route_traffic([0.05, 0.08], 8000, "ab")
    assert eg > ab
