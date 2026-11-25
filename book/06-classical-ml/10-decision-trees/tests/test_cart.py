import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification, make_regression
from sklearn.metrics import mutual_info_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from cart_scratch import (DecisionTreeScratch, best_split, cost_complexity_path, entropy, gini,
                          prune)
from cart_solutions import (grow_best_first, information_gain, pages_split_impurities,
                            same_tree_after_monotone_transform, xor_data, xor_hand_tree_predict,
                            xor_root_gini_decreases)


@pytest.fixture(scope="module")
def cls_data():
    X, y = make_classification(n_samples=800, n_features=8, n_informative=5, n_classes=3,
                               flip_y=0.1, random_state=0)
    return X[:560], y[:560], X[560:], y[560:]


@pytest.fixture(scope="module")
def cancer():
    X, y = load_breast_cancer(return_X_y=True)
    return X, y


def test_impurities_known_values():
    assert gini(np.array([5, 5])) == pytest.approx(0.5)
    assert entropy(np.array([5, 5])) == pytest.approx(1.0)
    assert gini(np.array([7, 0, 0])) == 0.0
    assert entropy(np.array([7, 0, 0])) == 0.0
    assert gini(np.array([1, 1, 1, 1])) == pytest.approx(0.75)
    assert entropy(np.array([1, 1, 1, 1])) == pytest.approx(2.0)
    p = np.linspace(0.01, 0.99, 30)
    counts = np.column_stack([1 - p, p]) * 100
    np.testing.assert_allclose(gini(counts), 2 * p * (1 - p))


def test_best_split_on_shop_data():
    minutes = np.arange(1, 11, dtype=float)
    pages = np.array([3, 8, 2, 7, 9, 4, 10, 5, 1, 6], dtype=float)
    y = np.array([0, 0, 0, 0, 1, 1, 0, 1, 1, 0])
    f, t, w = best_split(np.column_stack([minutes, pages]), y, "gini", 2)
    assert (f, t) == (0, 4.5)
    assert w == pytest.approx(0.6 * 4 / 9)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_depth_limited_classifier_matches_sklearn(cls_data, criterion):
    Xtr, ytr, Xte, yte = cls_data
    ours = DecisionTreeScratch(criterion=criterion, max_depth=5, min_samples_leaf=20).fit(Xtr, ytr)
    # leaves of >= 20 points avoid exact ties between features, where sklearn breaks ties
    # in a random feature order and we in column order
    sk = DecisionTreeClassifier(criterion=criterion, max_depth=5, min_samples_leaf=20,
                                random_state=0).fit(Xtr, ytr)
    np.testing.assert_allclose(ours.predict_proba(Xte), sk.predict_proba(Xte), atol=1e-12)
    np.testing.assert_allclose(ours.feature_importances(), sk.feature_importances_, atol=1e-12)
    assert ours.n_leaves() == sk.get_n_leaves() and ours.depth() == sk.get_depth()
    # node impurities in the same pre-order as sklearn's node array
    np.testing.assert_allclose([n.impurity for n in ours.nodes()], sk.tree_.impurity, atol=1e-12)


def test_full_tree_partitions_training_data_like_sklearn(cancer):
    X, y = cancer
    ours = DecisionTreeScratch().fit(X, y)
    sk = DecisionTreeClassifier(random_state=0).fit(X, y)
    assert np.array_equal(ours.predict(X), y)            # pure leaves: memorizes the data
    assert np.array_equal(sk.predict(X), y)
    assert ours.n_leaves() == sk.get_n_leaves()


def test_regressor_matches_sklearn():
    X, y = make_regression(n_samples=400, n_features=5, noise=5.0, random_state=1)
    ours = DecisionTreeScratch("squared_error", max_depth=5, min_samples_leaf=4).fit(X[:300], y[:300])
    sk = DecisionTreeRegressor(max_depth=5, min_samples_leaf=4, random_state=0).fit(X[:300], y[:300])
    np.testing.assert_allclose(ours.predict(X[300:]), sk.predict(X[300:]), rtol=1e-10, atol=1e-8)


def test_min_samples_leaf_respected(cls_data):
    Xtr, ytr, _, _ = cls_data
    tree = DecisionTreeScratch(min_samples_leaf=7).fit(Xtr, ytr)
    assert min(n.n_samples for n in tree.nodes() if n.is_leaf) >= 7


def test_constant_target_is_single_leaf():
    X = np.random.default_rng(0).normal(size=(20, 3))
    tree = DecisionTreeScratch().fit(X, np.ones(20, dtype=int))
    assert tree.n_leaves() == 1 and tree.depth() == 0
    reg = DecisionTreeScratch("squared_error").fit(X, np.full(20, 3.5))
    np.testing.assert_allclose(reg.predict(X), 3.5)


@pytest.mark.parametrize("which", ["classifier", "regressor"])
def test_pruning_path_matches_sklearn(cancer, which):
    if which == "classifier":
        X, y = cancer
        ours, sk = DecisionTreeScratch().fit(X, y), DecisionTreeClassifier(random_state=0)
    else:
        X, y = make_regression(n_samples=200, n_features=4, noise=10.0, random_state=2)
        ours = DecisionTreeScratch("squared_error", min_samples_leaf=5).fit(X, y)
        sk = DecisionTreeRegressor(min_samples_leaf=5, random_state=0)
    alphas, imps = cost_complexity_path(ours)
    path = sk.cost_complexity_pruning_path(X, y)
    np.testing.assert_allclose(alphas, path.ccp_alphas, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(imps, path.impurities, rtol=1e-9, atol=1e-12)
    assert np.all(np.diff(alphas) >= 0)


def test_prune_matches_sklearn_ccp_alpha(cancer):
    X, y = cancer
    full = DecisionTreeScratch().fit(X, y)
    a = np.unique(cost_complexity_path(full)[0])
    for alpha in np.sqrt(a[1:-1] * a[2:])[::2]:
        ours = prune(full, alpha)
        sk = DecisionTreeClassifier(ccp_alpha=alpha, random_state=0).fit(X, y)
        assert ours.n_leaves() == sk.get_n_leaves()
        assert np.array_equal(ours.predict(X), sk.predict(X))
    assert prune(full, 10.0).n_leaves() == 1
    assert prune(full, 0.0).n_leaves() == full.n_leaves()


def test_exercise_1_pages_split():
    r = pages_split_impurities()
    assert r["gini_left"] == pytest.approx(0.48)
    assert r["gini_right"] == pytest.approx(0.32)
    assert r["weighted_gini"] == pytest.approx(0.40)
    assert r["info_gain_bits"] == pytest.approx(0.1245, abs=1e-4)


def test_exercise_2_monotone_invariance(cancer):
    X, y = cancer
    assert same_tree_after_monotone_transform(X, y)


def test_exercise_3_information_gain_is_mutual_information():
    rng = np.random.default_rng(3)
    for _ in range(20):
        labels = rng.integers(0, 3, 60)
        go_left = rng.random(60) < 0.4
        mi_bits = mutual_info_score(labels, go_left) / np.log(2)    # sklearn uses nats
        assert information_gain(labels, go_left) == pytest.approx(mi_bits, abs=1e-12)


def test_exercise_4_xor():
    X, y = xor_data()
    np.testing.assert_allclose(xor_root_gini_decreases(X, y), 0.0, atol=1e-12)
    greedy = DecisionTreeScratch(max_depth=2).fit(X, y)
    assert (greedy.predict(X) == y).mean() < 0.8
    assert (xor_hand_tree_predict(X) == y).all()
    full = DecisionTreeScratch().fit(X, y)
    assert (full.predict(X) == y).all() and full.n_leaves() > 4


@pytest.mark.parametrize("k", [2, 5, 9, 15])
def test_exercise_5_best_first_matches_sklearn(cls_data, k):
    Xtr, ytr, Xte, _ = cls_data
    ours = grow_best_first(Xtr, ytr, max_leaf_nodes=k)
    sk = DecisionTreeClassifier(max_leaf_nodes=k, random_state=0).fit(Xtr, ytr)
    assert ours.n_leaves() == sk.get_n_leaves() == k
    np.testing.assert_allclose(ours.predict_proba(Xte), sk.predict_proba(Xte), atol=1e-12)
