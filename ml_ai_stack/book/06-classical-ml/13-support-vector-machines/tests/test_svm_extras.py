import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from svm_extras import (OneVsOneScratch, OneVsRestScratch, epsilon_insensitive_loss, logistic_loss,
                        zero_one_loss)


def wine():
    X, y = load_wine(return_X_y=True)
    Xa, Xb, ya, yb = train_test_split(X[:, :6], y, test_size=0.4, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xa)
    return sc.transform(Xa), sc.transform(Xb), ya, yb


def base():
    return SVC(kernel="linear", C=1.0)


def test_ovo_matches_sklearn_and_counts_pairs():
    Xa, Xb, ya, _ = wine()
    ours = OneVsOneScratch(base).fit(Xa, ya)
    ref = OneVsOneClassifier(base()).fit(Xa, ya)
    assert len(ours.models_) == 3
    assert np.array_equal(ours.predict(Xb), ref.predict(Xb))
    votes, _ = ours.votes(Xb)
    assert np.all(votes.sum(axis=1) == 3)             # every test point gets one vote per pair


def test_ovr_matches_sklearn():
    Xa, Xb, ya, _ = wine()
    ours = OneVsRestScratch(base).fit(Xa, ya)
    ref = OneVsRestClassifier(base()).fit(Xa, ya)
    assert np.array_equal(ours.predict(Xb), ref.predict(Xb))


def test_loss_values():
    m = np.array([-2.0, 0.0, 1.0, 3.0])
    assert np.allclose(np.maximum(0, 1 - m), [3, 1, 0, 0])
    assert np.allclose(logistic_loss(m), np.log1p(np.exp(-m)))
    assert np.allclose(zero_one_loss(m), [1, 1, 0, 0])
    assert np.isfinite(logistic_loss(np.array([-1000.0]))).all()
    assert np.allclose(epsilon_insensitive_loss(np.array([-1.0, 0.05, 0.3]), 0.1), [0.9, 0.0, 0.2])


def test_svr_large_epsilon_is_flat_and_points_outside_support_are_in_tube():
    r = np.random.default_rng(0)
    x = np.sort(r.uniform(0, 6, 80))
    y = np.sin(x) + 0.15 * r.standard_normal(80)
    flat = SVR(kernel="rbf", C=10, gamma=1, epsilon=3.0).fit(x[:, None], y)
    assert len(flat.support_) == 0 and np.ptp(flat.predict(x[:, None])) < 1e-12
    tight = SVR(kernel="rbf", C=10, gamma=1, epsilon=0.2).fit(x[:, None], y)
    res = np.abs(y - tight.predict(x[:, None]))
    mask = np.ones(80, bool)
    mask[tight.support_] = False
    assert np.all(res[mask] <= 0.2 + 1e-6)


def test_p_much_larger_than_n_interpolates():
    r = np.random.default_rng(0)
    y = r.integers(0, 2, 60)
    X = r.standard_normal((60, 2000))
    X[:, :50] += 0.3 * (2 * y[:, None] - 1)
    assert SVC(kernel="linear", C=1.0).fit(X, y).score(X, y) == 1.0
