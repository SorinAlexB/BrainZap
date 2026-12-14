import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

from adaboost_scratch import AdaBoostScratch, exp_loss_of_alpha, fit_stump, stump_predict


def data(seed=0, n=300):
    return make_classification(n_samples=n, n_features=6, n_informative=3, n_redundant=0,
                               class_sep=0.8, random_state=seed)


def test_stump_matches_brute_force():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = np.where(rng.uniform(size=40) < 0.5, -1, 1)
    w = rng.uniform(size=40)
    w /= w.sum()
    j, t, s, err = fit_stump(X, y, w)
    brute = min(np.sum(w * (stump_predict(X, jj, tt, ss) != y))
                for jj in range(3) for tt in (np.sort(X[:, jj])[:-1] + np.sort(X[:, jj])[1:]) / 2 for ss in (1, -1))
    assert np.isclose(err, brute)
    assert np.isclose(np.sum(w * (stump_predict(X, j, t, s) != y)), err)


def test_training_error_falls_over_rounds():
    X, y = data()
    m = AdaBoostScratch(60).fit(X, y)
    errs = [np.mean(m.predict(X, r) != y) for r in (1, 5, 20, 60)]
    assert errs[-1] < errs[0] and errs[2] <= errs[1] + 0.02
    assert errs[-1] < 0.2


def test_misclassified_points_gain_weight():
    X, y = data(1)
    m = AdaBoostScratch(3).fit(X, y)
    for r in range(3):
        h = stump_predict(X, *m.stumps_[r])
        wrong = h != (2 * y - 1)
        assert np.all(m.weights_[r + 1][wrong] > m.weights_[r][wrong])
        assert np.all(m.weights_[r + 1][~wrong] < m.weights_[r][~wrong])
        assert np.isclose(m.weights_[r + 1].sum(), 1.0)


def test_misclassified_weight_is_half_after_update():
    X, y = data(2)
    m = AdaBoostScratch(4).fit(X, y)
    for r in range(4):
        wrong = stump_predict(X, *m.stumps_[r]) != (2 * y - 1)
        assert np.isclose(m.weights_[r + 1][wrong].sum(), 0.5)


def test_alpha_is_the_exponential_loss_minimiser():
    X, y01 = data(3)
    y = 2 * y01 - 1
    w = np.random.default_rng(0).uniform(size=len(y))
    w /= w.sum()
    j, t, s, eps = fit_stump(X, y, w)
    h = stump_predict(X, j, t, s)
    closed = 0.5 * np.log((1 - eps) / eps)
    numeric = minimize_scalar(lambda a: exp_loss_of_alpha(a, y, h, w), bounds=(-5, 5), method="bounded").x
    assert abs(closed - numeric) < 1e-4


def test_comparable_to_sklearn_samme_stumps():
    # sklearn's stump picks splits by Gini, ours by weighted error, so predictions differ a little
    for seed in range(3):
        X, y = data(seed, 400)
        ours = AdaBoostScratch(40).fit(X, y)
        sk = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=40, random_state=0).fit(X, y)
        assert np.mean(ours.predict(X) == sk.predict(X)) > 0.85
        assert abs(np.mean(ours.predict(X) == y) - sk.score(X, y)) < 0.07
