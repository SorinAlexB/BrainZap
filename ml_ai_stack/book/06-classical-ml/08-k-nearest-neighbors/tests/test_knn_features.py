import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from knn_features import in_fold_knn_feature, oof_knn_feature, stacked_cv_auc, training_auc


def moons(n=600, seed=0):
    return make_moons(n_samples=n, noise=0.35, random_state=seed)


def test_oof_feature_ignores_own_label():
    X, y = moons(200)
    f0 = oof_knn_feature(X, y, 9, seed=3)
    for i in range(0, 200, 17):
        y2 = y.copy()
        y2[i] = 1 - y2[i]
        assert oof_knn_feature(X, y2, 9, seed=3)[i] == f0[i]


def test_in_fold_feature_does_use_own_label():
    X, y = moons(200)
    f0 = in_fold_knn_feature(X, y, 9)
    y2 = y.copy()
    y2[5] = 1 - y2[5]
    assert in_fold_knn_feature(X, y2, 9)[5] != f0[5]


def test_oof_feature_values_are_valid_votes():
    X, y = moons(150)
    f = oof_knn_feature(X, y, 10)
    assert f.shape == (150,) and np.all((f >= 0) & (f <= 1))
    assert np.allclose(f * 10, np.round(f * 10))        # multiples of 1/k


def test_stack_beats_linear_base_when_structure_is_local():
    X, y = moons(800)
    base, stack = stacked_cv_auc(X, y, 15)
    assert stack >= base + 0.02


def test_in_fold_feature_inflates_training_auc():
    X, y = moons(500, 1)
    honest = training_auc(X, y, oof_knn_feature(X, y, 5))
    leaky = training_auc(X, y, in_fold_knn_feature(X, y, 5))
    assert leaky > honest + 0.02


def test_sklearn_stacking_classifier_runs_and_matches_idea():
    X, y = moons(500, 2)
    st = StackingClassifier([("knn", KNeighborsClassifier(15))], final_estimator=LogisticRegression(),
                            passthrough=True, cv=5, stack_method="predict_proba")
    st.fit(X[:400], y[:400])
    assert st.score(X[400:], y[400:]) > 0.8
