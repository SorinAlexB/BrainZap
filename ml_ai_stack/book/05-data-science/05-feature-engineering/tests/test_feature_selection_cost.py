"""Tests for 5.5 step 9: filter and model-based selection, the knee, selection inside the CV loop, churn."""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from feature_selection_cost import abs_correlation, churn, cv_accuracy, forest_importance, knee, top_k


def _data(n=1200, seed=0):
    X, y = make_classification(n, n_features=30, n_informative=4, n_redundant=2, class_sep=0.9, flip_y=0.02,
                               shuffle=False, random_state=seed)
    p = np.random.default_rng(seed).permutation(n)
    return X[p], y[p]


def test_abs_correlation_matches_numpy_and_ignores_constant_columns():
    X, y = _data()
    X = np.c_[X, np.ones(len(y))]
    s = abs_correlation(X, y.astype(float))
    ref = [abs(np.corrcoef(X[:, j], y)[0, 1]) for j in range(5)]
    assert np.allclose(s[:5], ref) and s[-1] == 0.0


def test_top_k_returns_sorted_indices_and_breaks_ties_low():
    assert list(top_k(np.array([0.1, 0.9, 0.5, 0.9]), 2)) == [1, 3]
    assert list(top_k(np.array([0.5, 0.5, 0.5]), 2)) == [0, 1]


def test_model_based_selection_finds_the_signal_columns():
    X, y = _data()
    assert set(range(6)) <= set(top_k(forest_importance(X, y), 8))


def test_knee_is_the_smallest_k_within_tolerance():
    assert knee([1, 2, 5, 10], [0.70, 0.80, 0.86, 0.85], 0.01) == 5
    assert knee([1, 2, 5, 10], [0.70, 0.80, 0.86, 0.85], 0.1) == 2


def test_selection_outside_the_loop_inflates_scores_on_noise():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(100, 1000)), rng.integers(0, 2, 100)
    lr = LogisticRegression(max_iter=500)
    outside, inside = cv_accuracy(lr, X, y, 10, inside=False), cv_accuracy(lr, X, y, 10, inside=True)
    assert outside > 0.7 and inside < outside - 0.1


def test_churn_grows_when_many_noise_columns_are_kept():
    X, y = _data(1600)
    lr = LogisticRegression(max_iter=500)
    few = churn(lr, X[:1000], y[:1000], X[1000:], np.arange(6), n_pairs=4)
    many = churn(lr, X[:1000], y[:1000], X[1000:], np.arange(30), n_pairs=4)
    assert many > few


def test_sklearn_select_k_best_matches_the_scratch_ranking():
    from sklearn.feature_selection import SelectKBest, f_classif
    X, y = _data()
    kept = set(np.flatnonzero(SelectKBest(f_classif, k=6).fit(X, y).get_support()))
    assert kept == set(top_k(abs_correlation(X, y.astype(float)), 6))


def test_solution_best_within_budget():
    from feature_engineering_solutions import best_within_budget
    acc = [0.70, 0.76, 0.79, 0.78, 0.77]
    costs = [1, 1, 5, 5, 5]
    assert best_within_budget(acc, costs, 2) == (2, 0.76)
    assert best_within_budget(acc, costs, 7) == (3, 0.79)
    assert best_within_budget(acc, costs, 100) == (3, 0.79)
    assert best_within_budget(acc, costs, 0)[0] == 0
