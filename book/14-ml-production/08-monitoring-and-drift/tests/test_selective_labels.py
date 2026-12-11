import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from selective_labels import (approve, audit_sample, ht_recall_precision, make_applicants, make_transactions,
                              naive_recall_precision, old_score)


def scenario(seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(seed)
    Xo, yo = make_transactions(20000, rng, pattern_b=False)
    old = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=8, random_state=0).fit(Xo, yo)
    X, y = make_transactions(50000, rng, pattern_b=True)
    s = old.predict_proba(X)[:, 1]
    return X, y, s >= np.quantile(s, 0.92), rng


def test_flagged_only_recall_is_one_and_ipw_is_close_to_the_truth():
    X, y, flagged, rng = scenario()
    true_recall = (flagged & (y == 1)).sum() / y.sum()
    only = naive_recall_precision(y, flagged, flagged)
    assert only[0] == 1.0 and true_recall < 0.6
    est = [ht_recall_precision(y, flagged, *audit_sample(flagged, 0.02, np.random.default_rng(s)))[0] for s in range(30)]
    # audit_sample returns (labelled, pi), so the unpacking above passes them in order
    assert abs(np.mean(est) - true_recall) < 0.02
    lab, pi = audit_sample(flagged, 0.02, rng)
    naive = naive_recall_precision(y, flagged, lab)[0]
    assert naive > true_recall + 0.3                   # biased upwards


def test_precision_is_exact_when_every_flagged_row_is_labelled():
    X, y, flagged, rng = scenario(1)
    lab, pi = audit_sample(flagged, 0.05, rng)
    true_p = (flagged & (y == 1)).sum() / flagged.sum()
    assert ht_recall_precision(y, flagged, lab, pi)[1] == pytest.approx(true_p)
    assert naive_recall_precision(y, flagged, lab)[1] == pytest.approx(true_p)


def test_audit_sample_inclusion_probabilities():
    flagged = np.zeros(100000, bool)
    flagged[:5000] = True
    lab, pi = audit_sample(flagged, 0.02, np.random.default_rng(0))
    assert lab[:5000].all() and (pi[:5000] == 1).all() and (pi[5000:] == 0.02).all()
    assert abs(lab[5000:].mean() - 0.02) < 0.002


def test_ipw_weighting_recovers_population_totals():
    flagged = np.random.default_rng(0).random(60000) < 0.1
    y = (np.random.default_rng(1).random(60000) < 0.05).astype(int)
    lab, pi = audit_sample(flagged, 0.05, np.random.default_rng(2))
    est_total = (y[lab] / pi[lab]).sum()
    assert abs(est_total - y.sum()) / y.sum() < 0.1


def test_reject_inference_exploration_and_weights():
    rng = np.random.default_rng(0)
    X, y, p = make_applicants(40000, rng)
    Xt, yt, pt = make_applicants(40000, np.random.default_rng(5))
    rej = old_score(Xt) >= np.quantile(old_score(X), 0.6)
    appr, prob = approve(X, 0.6, 0.0, rng)
    assert appr.mean() == pytest.approx(0.6, abs=0.001) and (prob[~appr] == 0.0).all()
    base = LogisticRegression(C=100).fit(X[appr], y[appr]).predict_proba(Xt)[:, 1]
    ex, prob = approve(X, 0.6, 0.05, rng)
    w = (1 / prob)[ex]
    fixed = LogisticRegression(C=100).fit(X[ex], y[ex], sample_weight=w).predict_proba(Xt)[:, 1]
    assert abs(base[rej].mean() - pt[rej].mean()) > 0.15          # fit on approved only: biased in the rejected region
    assert abs(fixed[rej].mean() - pt[rej].mean()) < 0.08
    assert roc_auc_score(yt, fixed) > roc_auc_score(yt, base) + 0.05
