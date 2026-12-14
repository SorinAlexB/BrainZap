import numpy as np
import pytest
from scipy.spatial.distance import cdist
from sklearn.datasets import load_wine, make_classification, make_regression
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from knn_scratch import (KDTree, KNNClassifier, KNNRegressor, distance_contrast,
                         edge_length_for_fraction, kneighbors, neighbor_weights,
                         pairwise_distances)
from knn_solutions import (asymptotic_1nn_error_two_gaussians, bayes_error_two_gaussians,
                           cover_hart_bounds, distance_share, loo_knn_accuracy, points_needed,
                           simulate_knn_error, toy_exercise_points)


@pytest.fixture(scope="module")
def cls_data():
    X, y = make_classification(n_samples=500, n_features=6, n_informative=4, n_classes=3,
                               random_state=0)
    return StandardScaler().fit_transform(X), y


@pytest.mark.parametrize("p", [1, 2, 3, np.inf])
def test_pairwise_distances_match_scipy(p):
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(7, 4)), rng.normal(size=(9, 4))
    ref = cdist(A, B, "chebyshev") if np.isinf(p) else cdist(A, B, "minkowski", p=p)
    assert np.allclose(pairwise_distances(A, B, p), ref, atol=1e-10)


def test_kneighbors_sorted_and_self_first():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    dist, idx = kneighbors(X, X, k=4)
    assert np.all(np.diff(dist, axis=1) >= 0)
    assert np.array_equal(idx[:, 0], np.arange(50))
    with pytest.raises(ValueError):
        kneighbors(X, X, k=51)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("k", [1, 5, 16])
def test_classifier_matches_sklearn(cls_data, weights, k):
    X, y = cls_data
    ours = KNNClassifier(k, weights).fit(X[:350], y[:350])
    sk = KNeighborsClassifier(n_neighbors=k, weights=weights).fit(X[:350], y[:350])
    assert np.allclose(ours.predict_proba(X[350:]), sk.predict_proba(X[350:]), atol=1e-8)
    assert np.array_equal(ours.predict(X[350:]), sk.predict(X[350:]))


@pytest.mark.parametrize("p", [1, 2])
def test_regressor_matches_sklearn(p):
    X, y = make_regression(n_samples=300, n_features=4, noise=5.0, random_state=0)
    for w in ["uniform", "distance"]:
        ours = KNNRegressor(7, w, p).fit(X[:200], y[:200]).predict(X[200:])
        sk = KNeighborsRegressor(n_neighbors=7, weights=w, p=p).fit(X[:200], y[:200]).predict(X[200:])
        assert np.allclose(ours, sk, rtol=1e-9, atol=1e-8)


def test_probabilities_sum_to_one_and_string_labels():
    X, y, q = toy_exercise_points()
    clf = KNNClassifier(3).fit(X, y)
    assert np.allclose(clf.predict_proba(X).sum(axis=1), 1.0)
    assert set(clf.predict(X)) <= {"red", "blue"}


def test_distance_weights_zero_distance():
    w = neighbor_weights(np.array([[0.0, 1.0, 2.0], [0.5, 1.0, 2.0]]), "distance")
    assert np.array_equal(w[0], [1.0, 0.0, 0.0])
    assert np.allclose(w[1], [2.0, 1.0, 0.5])
    # with distance weights every training point predicts its own label
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 2)); y = rng.integers(0, 2, 40)
    assert np.array_equal(KNNClassifier(9, "distance").fit(X, y).predict(X), y)


def test_k_equal_n_predicts_majority():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(30, 2)); y = np.r_[np.zeros(18, int), np.ones(12, int)]
    assert np.all(KNNClassifier(30).fit(X, y).predict(rng.normal(size=(5, 2))) == 0)


@pytest.mark.parametrize("d", [2, 5])
def test_kdtree_matches_brute_force(d):
    rng = np.random.default_rng(d)
    X = rng.normal(size=(2000, d))
    tree = KDTree(X, leaf_size=8)
    for _ in range(10):
        q = rng.normal(size=d)
        dt, it = tree.query(q, k=7)
        db, ib = kneighbors(X, q[None, :], 7)
        assert np.array_equal(it, ib[0]) and np.allclose(dt, db[0])
    if d == 2:
        assert tree.n_distance_evals < 300


def test_curse_helpers():
    assert edge_length_for_fraction(0.01, 2) == pytest.approx(0.1)
    rng = np.random.default_rng(0)
    low = np.median([distance_contrast(500, 2, rng) for _ in range(10)])
    high = np.median([distance_contrast(500, 500, rng) for _ in range(10)])
    assert high < 0.3 < 10 < low


def test_exercise_distance_share():
    X = load_wine().data
    share = distance_share(X)
    assert share.sum() == pytest.approx(1.0)
    assert share[12] > 0.99
    assert np.allclose(distance_share(StandardScaler().fit_transform(X)), 1 / 13)


def test_exercise_loo_matches_sklearn(cls_data):
    X, y = cls_data
    X, y = X[:150], y[:150]
    for k in [1, 5]:
        ref = cross_val_score(KNeighborsClassifier(n_neighbors=k), X, y, cv=LeaveOneOut()).mean()
        assert loo_knn_accuracy(X, y, k) == pytest.approx(ref)


def test_exercise_points_needed():
    assert points_needed(0.1, 10, 1) == pytest.approx(100)
    assert points_needed(0.1, 10, 10) == pytest.approx(1e11)


def test_exercise_cover_hart():
    bayes = bayes_error_two_gaussians()
    r1 = asymptotic_1nn_error_two_gaussians()
    lo, hi = cover_hart_bounds(bayes)
    assert bayes == pytest.approx(0.1587, abs=1e-4)
    assert lo < r1 < hi and r1 == pytest.approx(0.2248, abs=1e-3)
    sim1 = simulate_knn_error(20000, 1)
    sim101 = simulate_knn_error(20000, 101)
    assert abs(sim1 - r1) < 0.025
    assert abs(sim101 - bayes) < 0.02
