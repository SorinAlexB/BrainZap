from itertools import product

import numpy as np
import pytest
from sklearn.linear_model import Perceptron

from aihistory import (TIMELINE, events_between, events_per_decade,
                       perceptron_predict, perceptron_train,
                       train_two_layer, two_layer_predict)
from aihistory_solutions import (citation_keys_unique_and_sorted,
                                 count_separable_boolean_functions,
                                 eliza_reply, mistake_bound)

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def test_timeline_sorted_with_sources():
    assert citation_keys_unique_and_sorted()
    assert TIMELINE[0].year == 1943 and TIMELINE[0].source == "McCulloch1943"


def test_events_between_inclusive_and_empty():
    years = [e.year for e in events_between(1956, 1958)]
    assert years == [1956, 1958]
    assert events_between(1900, 1910) == []


def test_events_per_decade_sums_to_total():
    assert sum(events_per_decade().values()) == len(TIMELINE)


@pytest.mark.parametrize("table", [[0, 0, 0, 1], [0, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0]])
def test_perceptron_learns_separable_functions(table):
    w, b, hist = perceptron_train(X, table)
    assert hist[-1] == 0
    assert (perceptron_predict(w, b, X) == table).all()


def test_perceptron_never_learns_xor():
    _, _, hist = perceptron_train(X, [0, 1, 1, 0], max_epochs=200)
    assert len(hist) == 200 and hist[-1] > 0


def test_perceptron_mistake_bound_holds():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        pts = rng.normal(size=(300, 2))
        d = np.array([1.0, -1.0]) / np.sqrt(2)
        pts = pts[np.abs(pts @ d) > 0.2]
        y = (pts @ d > 0).astype(int)
        _, _, hist = perceptron_train(pts, y, max_epochs=1000)
        assert hist[-1] == 0
        assert sum(hist) <= mistake_bound(pts, d)


def test_matches_sklearn_on_separable_data():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(200, 2))
    d = np.array([2.0, 1.0]) / np.sqrt(5)
    pts = pts[np.abs(pts @ d) > 0.3]
    y = (pts @ d > 0).astype(int)
    w, b, _ = perceptron_train(pts, y, max_epochs=1000)
    clf = Perceptron(max_iter=1000, tol=None, shuffle=False).fit(pts, y)
    assert (perceptron_predict(w, b, pts) == y).all() and clf.score(pts, y) == 1.0


def test_two_layer_solves_xor_for_a_known_seed():
    params = train_two_layer(X, [0, 1, 1, 0], seed=1)
    assert (two_layer_predict(params, X) == [0, 1, 1, 0]).all()


def test_two_boolean_inputs_count_is_14():
    assert count_separable_boolean_functions(2) == 14


def test_eliza():
    assert eliza_reply("I feel sad.") == "Why do you feel sad?"
    assert eliza_reply("My mother cooks") == "Tell me more about your mother cooks."
    assert eliza_reply("Hello") == "Please go on."


def test_three_inputs_count_is_104():
    assert count_separable_boolean_functions(3) == 104
