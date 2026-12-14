import warnings

import numpy as np
import statsmodels.api as sm
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from logit_extras import (coded_class_predictions, confounded_data, cosine, ols_scores, probs_from_baseline,
                          to_baseline_coding)


def test_ols_on_binary_target_leaves_the_unit_interval():
    d = load_breast_cancer()
    X = StandardScaler().fit_transform(d.data)
    fitted, _ = ols_scores(X, d.target)
    assert (fitted < 0).sum() > 0 and (fitted > 1).sum() > 0


def test_ols_direction_is_the_lda_direction_for_two_classes():
    d = load_breast_cancer()
    X = StandardScaler().fit_transform(d.data)
    _, w = ols_scores(X, d.target)
    lda = LinearDiscriminantAnalysis(solver="svd").fit(X, d.target)
    assert abs(cosine(w, lda.coef_[0])) > 0.999


def test_class_coding_changes_predictions():
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    a = coded_class_predictions(X, y, [1, 2, 3])
    b = coded_class_predictions(X, y, [2, 1, 3])
    assert (a != b).sum() >= 1
    assert (a == y).mean() > (b == y).mean()


def test_confounded_sign_flips_when_x_is_added():
    g, x, y = confounded_data()
    simple = sm.Logit(y, sm.add_constant(g)).fit(disp=0).params[1]
    adjusted = sm.Logit(y, sm.add_constant(np.column_stack([g, x]))).fit(disp=0).params[1]
    assert simple > 0 > adjusted


def _wine():
    w = load_wine()
    return StandardScaler().fit_transform(w.data[:, [0, 9]]), w.target


def test_baseline_coding_matches_mnlogit():
    X, y = _wine()
    sk = LogisticRegression(C=np.inf, tol=1e-12, max_iter=100_000).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mn = sm.MNLogit(y, sm.add_constant(X)).fit(disp=0, maxiter=500, method="newton")
    assert np.allclose(to_baseline_coding(sk.coef_, sk.intercept_, 0), np.asarray(mn.params), atol=1e-4)


def test_probabilities_do_not_depend_on_the_baseline_but_coefficients_do():
    X, y = _wine()
    sk = LogisticRegression(C=np.inf, tol=1e-12, max_iter=100_000).fit(X, y)
    p0 = probs_from_baseline(X, to_baseline_coding(sk.coef_, sk.intercept_, 0), 0)
    p2 = probs_from_baseline(X, to_baseline_coding(sk.coef_, sk.intercept_, 2), 2)
    assert np.allclose(p0, p2, atol=1e-10)
    assert np.allclose(p0, sk.predict_proba(X), atol=1e-6)
    assert not np.allclose(to_baseline_coding(sk.coef_, sk.intercept_, 0)[:, 0],
                           to_baseline_coding(sk.coef_, sk.intercept_, 2)[:, 0])
    # log-odds between classes 1 and 2 are the same under both parametrizations
    lo0 = np.log(p0[:, 1] / p0[:, 2])
    lo2 = np.log(p2[:, 1] / p2[:, 2])
    assert np.allclose(lo0, lo2)
