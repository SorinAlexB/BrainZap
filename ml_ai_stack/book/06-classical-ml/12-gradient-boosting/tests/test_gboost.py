import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_friedman1
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

from gboost_scratch import (GradientBoostingClassifierScratch, GradientBoostingRegressorScratch,
                            log_loss_from_logits, sigmoid, squared_loss)
from gboost_solutions import (GradientBoostingAbsoluteScratch, early_stopping_rounds,
                              newton_leaf_value)


@pytest.fixture(scope="module")
def reg_data():
    X, y = make_friedman1(n_samples=400, n_features=6, noise=0.5, random_state=1)
    return X[:300], y[:300], X[300:], y[300:]


@pytest.fixture(scope="module")
def clf_data():
    X, y = load_breast_cancer(return_X_y=True)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    return X[idx[:400]], y[idx[:400]], X[idx[400:]], y[idx[400:]]


def test_sigmoid_stable_and_correct():
    z = np.array([-1000.0, -5.0, 0.0, 5.0, 1000.0])
    s = sigmoid(z)
    assert np.all(np.isfinite(s))
    np.testing.assert_allclose(s[1:4], 1 / (1 + np.exp(-z[1:4])))
    assert s[0] == 0.0 and s[-1] == 1.0


def test_log_loss_matches_cross_entropy_and_gradient():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 50).astype(float)
    f = rng.normal(size=50)
    p = sigmoid(f)
    expected = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert log_loss_from_logits(y, f) == pytest.approx(expected, rel=1e-12)
    eps = 1e-6
    for i in range(5):
        num = (log_loss_from_logits(y[i:i + 1], f[i:i + 1] + eps)
               - log_loss_from_logits(y[i:i + 1], f[i:i + 1] - eps)) / (2 * eps)
        assert -num == pytest.approx(y[i] - p[i], abs=1e-6)


def test_regressor_matches_sklearn_exactly(reg_data):
    Xtr, ytr, Xte, _ = reg_data
    ours = GradientBoostingRegressorScratch(50, 0.1, 3, random_state=0).fit(Xtr, ytr)
    sk = GradientBoostingRegressor(n_estimators=50, learning_rate=0.1, max_depth=3, random_state=0).fit(Xtr, ytr)
    np.testing.assert_allclose(ours.predict(Xte), sk.predict(Xte), atol=1e-10)


def test_regressor_train_loss_decreases_and_init_is_mean(reg_data):
    Xtr, ytr, _, _ = reg_data
    m = GradientBoostingRegressorScratch(40, 0.1, 2).fit(Xtr, ytr)
    assert m.init_ == pytest.approx(ytr.mean())
    assert all(b <= a + 1e-12 for a, b in zip(m.train_loss_, m.train_loss_[1:]))
    staged = list(m.staged_predict(Xtr))
    np.testing.assert_allclose(staged[-1], m.predict(Xtr))
    assert squared_loss(ytr, staged[-1]) == pytest.approx(m.train_loss_[-1])


def test_classifier_matches_sklearn_on_train(clf_data):
    Xtr, ytr, Xte, yte = clf_data
    ours = GradientBoostingClassifierScratch(60, 0.1, 2).fit(Xtr, ytr)
    sk = GradientBoostingClassifier(n_estimators=60, learning_rate=0.1, max_depth=2, random_state=0).fit(Xtr, ytr)
    np.testing.assert_allclose(ours.decision_function(Xtr), sk.decision_function(Xtr), atol=1e-9)
    assert np.mean(ours.predict(Xte) == sk.predict(Xte)) > 0.97
    assert ours.init_ == pytest.approx(np.log(ytr.mean() / (1 - ytr.mean())))
    proba = ours.predict_proba(Xte)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_classifier_rejects_bad_labels():
    X = np.zeros((4, 1))
    with pytest.raises(ValueError):
        GradientBoostingClassifierScratch(2).fit(X, np.array([0, 1, 2, 1]))
    with pytest.raises(ValueError):
        GradientBoostingClassifierScratch(2).fit(X, np.ones(4))


def test_newton_leaf_value_minimizes_leaf_loss_approximately():
    y = np.array([1.0, 1.0, 0.0, 1.0])
    f = np.array([0.0, 0.2, -0.1, 0.4])
    gamma = newton_leaf_value(y, f)
    p = sigmoid(f)
    assert gamma == pytest.approx(np.sum(y - p) / np.sum(p * (1 - p)))
    grid = np.linspace(-3, 3, 6001)
    losses = [log_loss_from_logits(y, f + g) for g in grid]
    exact = grid[int(np.argmin(losses))]
    assert abs(gamma - exact) < 0.15          # one Newton step lands near the optimum
    assert log_loss_from_logits(y, f + gamma) < log_loss_from_logits(y, f)


def test_absolute_loss_booster_init_median_and_robust(reg_data):
    Xtr, ytr, Xte, yte = reg_data
    y_out = ytr.copy()
    y_out[:10] += 200.0                      # gross outliers
    m = GradientBoostingAbsoluteScratch(100, 0.1, 3).fit(Xtr, y_out)
    assert m.init_ == pytest.approx(np.median(y_out))
    sq = GradientBoostingRegressorScratch(100, 0.1, 3).fit(Xtr, y_out)
    mae = lambda a, b: np.mean(np.abs(a - b))
    assert mae(yte, m.predict(Xte)) < mae(yte, sq.predict(Xte))
    sk = GradientBoostingRegressor(loss="absolute_error", n_estimators=100, learning_rate=0.1,
                                   max_depth=3, random_state=0).fit(Xtr, y_out)
    np.testing.assert_allclose(m.predict(Xtr), sk.predict(Xtr), atol=1e-8)


def test_early_stopping_rounds():
    curve = [5.0, 4.0, 3.0, 3.5, 2.9, 3.0, 3.1, 3.2, 3.3]
    assert early_stopping_rounds(curve, patience=3) == 5
    assert early_stopping_rounds(curve, patience=10) == 5
    assert early_stopping_rounds([3.0, 2.0, 1.0], patience=1) == 3
    with pytest.raises(ValueError):
        early_stopping_rounds([], patience=2)
