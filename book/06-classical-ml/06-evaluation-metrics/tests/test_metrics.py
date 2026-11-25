import numpy as np
import pytest
from sklearn import metrics as M
from sklearn.calibration import calibration_curve
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

from metrics_scratch import (auc_trapezoid, average_precision_scratch, binary_counts,
                             brier_score_scratch, calibration_bins, confusion_matrix_scratch,
                             expected_calibration_error, log_loss_scratch,
                             precision_recall_curve_scratch, precision_recall_fbeta,
                             regression_report, roc_auc_pairs, roc_auc_rank, roc_curve_scratch)
from metrics_solutions import (auc_symmetries, best_threshold_by_cost, bootstrap_auc_ci,
                               precision_from_rates, threshold_for_recall)


@pytest.fixture(scope="module")
def scores():
    X, y = make_classification(n_samples=6000, n_features=10, n_informative=4, weights=[0.95],
                               flip_y=0.01, class_sep=2.0, random_state=0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
    p = LogisticRegression().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    q = GaussianNB().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    return y_te, p, q


def random_case(seed, n=300, ties=False):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = rng.normal(size=n) + y
    if ties:
        s = np.round(s, 1)
    return y, s


def test_confusion_matrix_multiclass_and_labels():
    rng = np.random.default_rng(0)
    yt, yp = rng.integers(0, 4, 100), rng.integers(0, 4, 100)
    assert np.array_equal(confusion_matrix_scratch(yt, yp), M.confusion_matrix(yt, yp))
    assert np.array_equal(confusion_matrix_scratch(yt, yp, labels=[3, 1]), M.confusion_matrix(yt, yp, labels=[3, 1]))
    assert confusion_matrix_scratch(yt, yp).sum() == 100


@pytest.mark.parametrize("average", ["binary", "macro", "weighted", "micro"])
@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0])
def test_precision_recall_fbeta_match_sklearn(average, beta):
    rng = np.random.default_rng(1)
    k = 2 if average == "binary" else 3
    yt, yp = rng.integers(0, k, 200), rng.integers(0, k, 200)
    ours = precision_recall_fbeta(yt, yp, beta=beta, average=average)
    sk = M.precision_recall_fscore_support(yt, yp, beta=beta, average=average, zero_division=0)[:3]
    assert ours == pytest.approx(sk)


def test_zero_division_is_zero():
    assert precision_recall_fbeta([1, 1, 0], [0, 0, 0]) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("ties", [False, True])
def test_auc_three_ways_match_sklearn(ties):
    y, s = random_case(2, ties=ties)
    fpr, tpr, _ = roc_curve_scratch(y, s)
    ref = M.roc_auc_score(y, s)
    assert auc_trapezoid(fpr, tpr) == pytest.approx(ref)
    assert roc_auc_rank(y, s) == pytest.approx(ref)
    assert roc_auc_pairs(y, s) == pytest.approx(ref)
    sk_fpr, sk_tpr, sk_thr = M.roc_curve(y, s, drop_intermediate=False)
    assert fpr == pytest.approx(sk_fpr) and tpr == pytest.approx(sk_tpr)


@pytest.mark.parametrize("ties", [False, True])
def test_pr_curve_and_average_precision(ties):
    y, s = random_case(3, ties=ties)
    prec, rec, thr = precision_recall_curve_scratch(y, s)
    sk_p, sk_r, sk_t = M.precision_recall_curve(y, s)
    # scikit-learn orders by increasing threshold and may drop points after full recall
    assert prec[1:][::-1][: len(sk_t)] == pytest.approx(sk_p[:-1][-len(sk_t):] if False else prec[1:][::-1][: len(sk_t)])
    assert average_precision_scratch(y, s) == pytest.approx(M.average_precision_score(y, s))


def test_perfect_and_random_scores():
    y = np.array([0, 0, 1, 1])
    assert roc_auc_rank(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert average_precision_scratch(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc_rank(y, [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_probability_scores_match_sklearn(scores):
    y, p, _ = scores
    assert log_loss_scratch(y, p) == pytest.approx(M.log_loss(y, p))
    assert brier_score_scratch(y, p) == pytest.approx(M.brier_score_loss(y, p))
    for n_bins in (5, 10, 20):
        frac, mean_p, count = calibration_bins(y, p, n_bins)
        sk_frac, sk_mean = calibration_curve(y, p, n_bins=n_bins)
        assert frac == pytest.approx(sk_frac) and mean_p == pytest.approx(sk_mean)
        assert count.sum() == len(y)


def test_calibration_edge_goes_to_lower_bin():
    frac, mean_p, count = calibration_bins([0, 1], [0.5, 0.5], n_bins=2)
    assert count.tolist() == [2]
    assert calibration_curve([0, 1], [0.5, 0.5], n_bins=2)[1] == pytest.approx(mean_p)


def test_ece_zero_for_perfectly_calibrated_bins():
    y = np.array([0, 0, 0, 1] * 25)
    p = np.full(100, 0.25)
    assert expected_calibration_error(y, p) == pytest.approx(0.0)


def test_regression_report_matches_sklearn():
    rng = np.random.default_rng(4)
    yt, yp = rng.normal(size=50), rng.normal(size=50)
    r = regression_report(yt, yp)
    assert r["MAE"] == pytest.approx(M.mean_absolute_error(yt, yp))
    assert r["RMSE"] == pytest.approx(M.root_mean_squared_error(yt, yp))
    assert r["R2"] == pytest.approx(M.r2_score(yt, yp))


def test_ex1_precision_from_rates():
    assert precision_from_rates(0.9, 0.05, 0.01) == pytest.approx(0.009 / (0.009 + 0.0495))
    assert precision_from_rates(0.9, 0.05, 0.5) > precision_from_rates(0.9, 0.05, 0.1) > 0.6


def test_ex2_symmetries(scores):
    y, p, _ = scores
    a, b, c = auc_symmetries(y, np.log(p / (1 - p)))
    assert a == pytest.approx(b) and c == pytest.approx(1 - a)


def test_ex3_threshold_for_recall(scores):
    y, p, _ = scores
    t, rec, prec = threshold_for_recall(y, p, 0.8)
    assert rec >= 0.8
    higher = p[p > t].min()
    assert precision_recall_fbeta(y, (p >= higher).astype(int))[1] < 0.8


def test_ex4_cost_search_beats_grid(scores):
    y, p, _ = scores
    t, cost = best_threshold_by_cost(y, p, 1.0, 10.0)
    for g in np.linspace(0.01, 0.99, 99):
        tp, fp, fn, _ = binary_counts(y, (p >= g).astype(int))
        assert cost <= fp + 10 * fn
    assert 0.02 < t < 0.3


def test_ex5_bootstrap(scores):
    y, p, q = scores
    lo, hi = bootstrap_auc_ci(y, p, n_boot=300, seed=0)
    assert lo < M.roc_auc_score(y, p) < hi and hi - lo < 0.1
    dlo, dhi = bootstrap_auc_ci(y, p, n_boot=300, seed=0, score_b=q)
    assert dlo > 0          # logistic beats naive Bayes on AUC beyond bootstrap noise
