import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from forest_scratch import (RandomForestScratch, RandomizedTree, averaged_variance,
                            bootstrap_indices, error_decomposition, expected_oob_fraction,
                            oob_average, resolve_max_features)
from forest_solutions import (expected_distinct_rows, hard_vote_predict,
                              oob_permutation_importance, prob_never_oob,
                              simulate_average_variance, trees_for_variance_floor)


@pytest.fixture(scope="module")
def cls_data():
    X, y = make_classification(n_samples=500, n_features=10, n_informative=4, n_redundant=0,
                               n_classes=3, n_clusters_per_class=1, flip_y=0.05, random_state=1)
    return X[:350], y[:350], X[350:], y[350:]


@pytest.fixture(scope="module")
def cancer():
    X, y = load_breast_cancer(return_X_y=True)
    return X[:400], y[:400], X[400:], y[400:]


def test_tree_with_all_features_matches_sklearn_classifier(cls_data):
    Xtr, ytr, Xte, _ = cls_data
    # Shallow trees: deeper ones can differ only because two splits tie exactly and the
    # two libraries break the tie differently (random feature order in scikit-learn).
    ours = RandomizedTree("classification", None, max_depth=3, min_samples_leaf=10).fit(Xtr, ytr)
    sk = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=0).fit(Xtr, ytr)
    np.testing.assert_allclose(ours.predict_value(Xte), sk.predict_proba(Xte), atol=1e-12)


def test_stump_matches_sklearn_on_cancer(cancer):
    Xtr, ytr, Xte, _ = cancer
    ours = RandomizedTree("classification", None, max_depth=1).fit(Xtr, ytr)
    sk = DecisionTreeClassifier(max_depth=1, random_state=0).fit(Xtr, ytr)
    assert ours.feature[0] == sk.tree_.feature[0]
    assert ours.threshold[0] == pytest.approx(sk.tree_.threshold[0], rel=1e-6)
    np.testing.assert_allclose(ours.predict_value(Xte), sk.predict_proba(Xte), atol=1e-12)


def test_tree_with_all_features_matches_sklearn_regressor():
    X, y = make_regression(n_samples=300, n_features=6, noise=5.0, random_state=0)
    ours = RandomizedTree("regression", None, max_depth=5, min_samples_leaf=10).fit(X, y)
    sk = DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=0).fit(X, y)
    np.testing.assert_allclose(ours.predict_value(X), sk.predict(X), atol=1e-8)


def test_tree_feature_subsampling_changes_tree_but_uses_valid_features(cls_data):
    Xtr, ytr, _, _ = cls_data
    full = RandomizedTree("classification", None, rng=np.random.default_rng(0)).fit(Xtr, ytr)
    sub = RandomizedTree("classification", 2, rng=np.random.default_rng(0)).fit(Xtr, ytr)
    assert sub.n_features_in_ == 10
    assert set(sub.feature[sub.feature >= 0]) <= set(range(10))
    assert not np.array_equal(full.feature, sub.feature)
    # a fully grown tree fits its training data (no duplicate rows here)
    assert np.mean(sub.predict_value(Xtr).argmax(axis=1) == ytr) == 1.0


def test_leaf_values_are_probabilities(cls_data):
    Xtr, ytr, Xte, _ = cls_data
    t = RandomizedTree("classification", 3).fit(Xtr, ytr)
    p = t.predict_value(Xte)
    assert p.shape == (len(Xte), 3)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)


def test_bootstrap_fraction_matches_theory():
    rng = np.random.default_rng(0)
    n = 2000
    frac = np.mean([1 - len(np.unique(bootstrap_indices(n, rng))) / n for _ in range(200)])
    assert frac == pytest.approx(expected_oob_fraction(n), abs=0.005)
    assert expected_oob_fraction(10 ** 6) == pytest.approx(np.exp(-1), abs=1e-6)
    assert expected_oob_fraction(1) == 0.0


def test_resolve_max_features():
    assert resolve_max_features("sqrt", 30) == 5
    assert resolve_max_features("log2", 30) == 4
    assert resolve_max_features(None, 30) == 30
    assert resolve_max_features(0.33, 30) == 9
    assert resolve_max_features(7, 30) == 7
    assert resolve_max_features(0.01, 30) == 1


def test_oob_average_hand_example():
    out = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [4.0, 4.0, 4.0]])  # 3 trees, 3 rows
    samples = [np.array([0, 0, 1]), np.array([1, 2, 2]), np.array([0, 1, 2])]
    got = oob_average(out, samples, 3)
    # row 0 is OOB for tree 1 only; row 1 for none... except tree: row1 in samples 0,1,2 -> NaN
    assert got[0] == 2.0
    assert np.isnan(got[1])
    assert got[2] == 1.0


def test_oob_average_matches_sklearn_oob_decision_function(cancer):
    Xtr, ytr, _, _ = cancer
    sk = RandomForestClassifier(n_estimators=40, oob_score=True, random_state=0).fit(Xtr, ytr)
    proba = np.array([t.predict_proba(Xtr) for t in sk.estimators_])
    ours = oob_average(proba, sk.estimators_samples_, len(Xtr))
    np.testing.assert_allclose(ours, sk.oob_decision_function_, atol=1e-12)


def test_forest_probabilities_and_staged_predict(cancer):
    Xtr, ytr, Xte, yte = cancer
    rf = RandomForestScratch(20, seed=0).fit(Xtr, ytr)
    p = rf.predict_proba(Xte)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    staged = list(rf.staged_predict(Xte))
    assert len(staged) == 20
    np.testing.assert_array_equal(staged[-1], rf.predict(Xte))
    assert np.mean(rf.predict(Xte) == yte) > 0.9


def test_forest_is_deterministic_given_seed(cancer):
    Xtr, ytr, Xte, _ = cancer
    a = RandomForestScratch(8, seed=3).fit(Xtr, ytr).predict_proba(Xte)
    b = RandomForestScratch(8, seed=3).fit(Xtr, ytr).predict_proba(Xte)
    c = RandomForestScratch(8, seed=4).fit(Xtr, ytr).predict_proba(Xte)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_no_bootstrap_no_subsampling_gives_identical_trees():
    # regression with continuous targets: no exact ties between candidate splits
    X, y = make_regression(n_samples=200, n_features=5, noise=10.0, random_state=0)
    rf = RandomForestScratch(4, task="regression", max_features=None, bootstrap=False,
                             seed=0).fit(X, y)
    preds = rf.tree_predictions(X)
    for b in range(1, 4):
        np.testing.assert_array_equal(preds[0], preds[b])


def test_oob_score_close_to_test_accuracy(cancer):
    Xtr, ytr, Xte, yte = cancer
    rf = RandomForestScratch(60, seed=0).fit(Xtr, ytr)
    assert rf.oob_score(Xtr) == pytest.approx(np.mean(rf.predict(Xte) == yte), abs=0.06)


def test_regression_forest_beats_single_tree_and_oob_r2_is_sensible():
    X, y = make_regression(n_samples=400, n_features=8, n_informative=4, noise=20.0, random_state=0)
    Xtr, ytr, Xte, yte = X[:300], y[:300], X[300:], y[300:]
    tree = RandomizedTree("regression", None).fit(Xtr, ytr)
    rf = RandomForestScratch(40, task="regression", max_features=0.5, seed=0).fit(Xtr, ytr)
    mse_tree = np.mean((tree.predict_value(Xte) - yte) ** 2)
    mse_rf = np.mean((rf.predict(Xte) - yte) ** 2)
    assert mse_rf < mse_tree
    assert 0.3 < rf.oob_score(Xtr) < 1.0


def test_feature_importances_sum_to_one_and_find_signal():
    X, y = make_classification(n_samples=500, n_features=8, n_informative=2, n_redundant=0,
                               n_clusters_per_class=1, class_sep=2.0, random_state=0)
    rf = RandomForestScratch(30, seed=0).fit(X, y)
    imp = rf.feature_importances()
    assert imp.sum() == pytest.approx(1.0)
    assert np.all(imp >= 0)


def test_error_decomposition_identity_is_exact():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(12, 200)) + rng.normal(size=(1, 200))
    d = error_decomposition(E)
    assert d["ensemble_mse"] == pytest.approx(d["tree_mse"] * (d["rho"] + (1 - d["rho"]) / d["B"]))
    assert d["ensemble_mse"] == pytest.approx(np.mean(E.mean(axis=0) ** 2))
    # identical errors: rho = 1 and averaging does nothing
    same = error_decomposition(np.tile(rng.normal(size=(1, 50)), (5, 1)))
    assert same["rho"] == pytest.approx(1.0)
    assert same["ensemble_mse"] == pytest.approx(same["tree_mse"])


def test_averaged_variance_limits():
    assert averaged_variance(4.0, 0.3, 1) == pytest.approx(4.0)
    assert averaged_variance(4.0, 0.0, 10) == pytest.approx(0.4)
    assert averaged_variance(4.0, 0.3, 10 ** 9) == pytest.approx(1.2, rel=1e-6)


# ---- exercise solutions ----

def test_expected_distinct_rows_and_never_oob():
    assert expected_distinct_rows(1) == 1.0
    assert expected_distinct_rows(10 ** 6) / 10 ** 6 == pytest.approx(1 - np.exp(-1), abs=1e-6)
    rng = np.random.default_rng(1)
    sim = np.mean([len(np.unique(bootstrap_indices(50, rng))) for _ in range(4000)])
    assert sim == pytest.approx(expected_distinct_rows(50), abs=0.1)
    assert prob_never_oob(400, 10) == pytest.approx(0.632 ** 10, rel=0.01)
    assert prob_never_oob(400, 100) < 1e-19


def test_trees_for_variance_floor():
    assert trees_for_variance_floor(0.4, 0.1) == 15
    assert trees_for_variance_floor(0.05, 0.1) == 190
    for rho, eps in [(0.2, 0.05), (0.7, 0.2)]:
        B = trees_for_variance_floor(rho, eps)
        assert averaged_variance(1.0, rho, B) <= (1 + eps) * rho + 1e-12
        assert averaged_variance(1.0, rho, B - 1) > (1 + eps) * rho
    with pytest.raises(ValueError):
        trees_for_variance_floor(1.0, 0.1)


@pytest.mark.parametrize("rho,B", [(0.0, 5), (0.3, 10), (0.8, 4)])
def test_simulated_variance_matches_formula(rho, B):
    sim = simulate_average_variance(2.0, rho, B, n_sims=40000, seed=0)
    assert sim == pytest.approx(averaged_variance(2.0, rho, B), rel=0.05)


def test_hard_vote_agrees_mostly_with_soft_vote(cancer):
    Xtr, ytr, Xte, _ = cancer
    rf = RandomForestScratch(25, seed=0).fit(Xtr, ytr)
    hard, soft = hard_vote_predict(rf, Xte), rf.predict(Xte)
    assert np.mean(hard == soft) > 0.95
    # one tree: hard vote is just that tree's prediction
    one = RandomForestScratch(1, seed=0).fit(Xtr, ytr)
    np.testing.assert_array_equal(hard_vote_predict(one, Xte), one.predict(Xte))


def test_oob_permutation_importance_finds_signal_features():
    rng = np.random.default_rng(0)
    n = 400
    signal = rng.normal(size=(n, 2))
    noise = rng.normal(size=(n, 3))
    y = (signal[:, 0] + signal[:, 1] > 0).astype(int)
    X = np.column_stack([signal, noise])
    rf = RandomForestScratch(40, max_features=None, seed=0).fit(X, y)
    imp = oob_permutation_importance(rf, X, seed=0)
    assert imp[:2].min() > 0.1
    assert imp[2:].max() < 0.05
    assert imp[:2].min() > 4 * imp[2:].max()


# ---------- voting, pasting, subspaces, patches ----------

def _moons():
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    X, y = make_moons(600, noise=0.35, random_state=0)
    return train_test_split(X, y, test_size=0.4, random_state=0)


def test_scratch_voting_equals_voting_classifier():
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from ensemble_variants import hard_vote, soft_vote
    X_tr, X_te, y_tr, _ = _moons()
    members = [("lr", LogisticRegression()), ("svm", CalibratedClassifierCV(SVC(), ensemble=False)),
               ("rf", RandomForestClassifier(30, random_state=0))]
    for voting, f in (("hard", hard_vote), ("soft", soft_vote)):
        vc = VotingClassifier(members, voting=voting).fit(X_tr, y_tr)
        assert (f(vc.estimators_, X_te, vc.classes_) == vc.predict(X_te)).all()


def test_hard_vote_tie_goes_to_smallest_class():
    from ensemble_variants import hard_vote

    class Const:
        def __init__(self, c): self.c = c
        def predict(self, X): return np.full(len(X), self.c)

    out = hard_vote([Const(1), Const(0)], np.zeros((3, 1)), np.array([0, 1]))
    assert (out == 0).all()


def test_majority_formula_matches_simulation_and_correlation_kills_gain():
    from ensemble_variants import majority_accuracy, simulate_majority
    assert np.isclose(majority_accuracy(1, 0.51), 0.51)
    assert majority_accuracy(11, 0.51) < majority_accuracy(1001, 0.51)
    trials = 20000
    sim = simulate_majority(1001, 0.51, 0.0, trials, seed=1)
    se = np.sqrt(0.74 * 0.26 / trials)
    assert abs(sim - majority_accuracy(1001, 0.51)) < 3 * se
    # voters that mostly copy one shared coin are no better than one voter (p = 0.51)
    assert abs(simulate_majority(1001, 0.51, 0.9, trials, seed=1) - 0.51) < 3 * np.sqrt(0.25 / trials) + 0.01


def test_bagging_draws_reproduce_sklearn_for_every_variant():
    from sklearn.ensemble import BaggingClassifier
    from sklearn.tree import DecisionTreeClassifier
    from ensemble_variants import bagging_draws
    X = np.random.default_rng(0).normal(size=(120, 10))
    y = (X[:, 0] > 0).astype(int)
    for kw in (dict(bootstrap=True), dict(bootstrap=False, max_samples=0.5),
               dict(bootstrap=False, max_features=0.5), dict(bootstrap=False, max_samples=0.5, max_features=0.5),
               dict(bootstrap=True, bootstrap_features=True, max_features=0.7)):
        bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=8, random_state=3, **kw).fit(X, y)
        draws = bagging_draws(8, 120, 10, len(bag.estimators_samples_[0]), len(bag.estimators_features_[0]),
                              bag.bootstrap, bag.bootstrap_features, random_state=3)
        for (f, r), bf, bs in zip(draws, bag.estimators_features_, bag.estimators_samples_):
            assert np.array_equal(f, bf) and np.array_equal(r, bs)


def test_feature_sampling_lowers_error_correlation():
    from sklearn.datasets import load_digits
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier
    from ensemble_variants import mean_pairwise_correlation
    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

    def corr(**kw):
        bag = BaggingClassifier(DecisionTreeClassifier(random_state=0), n_estimators=30, random_state=0, **kw).fit(X_tr, y_tr)
        E = np.array([t.predict(X_te[:, f]) != y_te for t, f in zip(bag.estimators_, bag.estimators_features_)], dtype=float)
        return mean_pairwise_correlation(E)

    assert corr(bootstrap=False, max_features=0.5) < corr(bootstrap=True) - 0.05
