import warnings

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB as SkGaussianNB

from discriminant_scenarios import (METHODS, draw_scenario, fit_gaussian_nb, make_method, mixed_difference,
                                    nb_log_odds, run_scenarios, second_difference_along_line)
from discriminant_scratch import make_two_gaussians

warnings.simplefilter("ignore")
X2, y2 = make_two_gaussians(600, sep=1.5, cov_ratio=2.0, seed=1)
RNG = np.random.default_rng(0)
LINES = [(RNG.normal(size=2), RNG.normal(size=2)) for _ in range(20)]


def _max_second_diff(f):
    return max(abs(second_difference_along_line(f, p, d)) for p, d in LINES)


def _max_mixed_diff(f):
    return max(abs(mixed_difference(f, p)) for p, _ in LINES)


def test_nb_log_odds_matches_sklearn_gaussian_nb():
    m = fit_gaussian_nb(X2, y2)
    sk = SkGaussianNB(var_smoothing=0.0).fit(X2, y2)
    ref = sk.predict_log_proba(X2)
    assert np.allclose(nb_log_odds(m, X2), ref[:, 1] - ref[:, 0], atol=1e-8)


def test_shared_variance_nb_has_exactly_linear_log_odds():
    f = lambda X: nb_log_odds(fit_gaussian_nb(X2, y2, shared_variance=True), X)
    assert _max_second_diff(f) < 1e-10


def test_class_specific_variance_nb_is_additive_but_not_linear():
    f = lambda X: nb_log_odds(fit_gaussian_nb(X2, y2), X)
    assert _max_mixed_diff(f) < 1e-10          # additive: g1(x1) + g2(x2)
    assert _max_second_diff(f) > 1e-2          # but curved


def test_qda_log_odds_have_interactions_and_lda_log_odds_are_linear():
    def lo(model):
        def f(X):
            lp = model.predict_log_proba(X)
            return lp[:, 1] - lp[:, 0]
        return f
    qda = QuadraticDiscriminantAnalysis().fit(X2, y2)
    lda = LinearDiscriminantAnalysis().fit(X2, y2)
    assert _max_mixed_diff(lo(qda)) > 1e-2
    assert _max_second_diff(lo(lda)) < 1e-9


def test_shared_variance_nb_is_lda_with_diagonal_covariance():
    m = fit_gaussian_nb(X2, y2, shared_variance=True)
    mu0, mu1, v = m["mu"][0], m["mu"][1], m["var"][0]
    w = (mu1 - mu0) / v
    b = m["log_prior_ratio"] - 0.5 * np.sum((mu1 ** 2 - mu0 ** 2) / v)
    assert np.allclose(nb_log_odds(m, X2), X2 @ w + b)


def test_scenarios_have_balanced_labels_and_valid_names():
    rng = np.random.default_rng(1)
    for k in range(1, 7):
        X, y = draw_scenario(k, 30, rng)
        assert X.shape == (60, 2) and y.sum() == 30
    for m in METHODS:
        make_method(m)


R = run_scenarios(n_reps=12, n_test_per_class=600, seed=3)


def test_scenario_1_linear_methods_beat_knn1():
    e = {m: R[1][m].mean() for m in METHODS}
    assert e["LDA"] < e["kNN-1"] and e["logistic"] < e["kNN-1"]


def test_scenario_4_qda_beats_lda():
    assert R[4]["QDA"].mean() < R[4]["LDA"].mean()


def test_scenario_6_cv_knn_beats_lda():
    assert R[6]["kNN-CV"].mean() < R[6]["LDA"].mean()
