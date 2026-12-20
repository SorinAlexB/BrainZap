from collections import Counter

import numpy as np
import pytest

from training_data import (ABSTAIN, LFS, active_learning, apply_lfs, bow, label_model, lf_summary, majority_vote,
                           make_fraud, make_reviews, precision_recall_at, prior_correction, reservoir_sample,
                           stratified_sample, threshold_for_precision, train_on_soft_labels)


def test_reservoir_is_uniform():
    kept = Counter(i for s in range(2000) for i in reservoir_sample(range(10), 5, seed=s))
    assert all(abs(c - 1000) < 120 for c in kept.values())
    assert reservoir_sample(range(3), 5) == [0, 1, 2]


def test_stratified_keeps_rare_group():
    g = np.array(["a"] * 980 + ["b"] * 20)
    idx = stratified_sample(g, 50)
    assert (g[idx] == "b").sum() >= 1 and len(set(idx)) == len(idx)


def test_lfs_and_majority_vote():
    texts, y = make_reviews(800, seed=3)
    L = apply_lfs(texts)
    assert L.shape == (800, len(LFS)) and set(np.unique(L)) <= {ABSTAIN, 0, 1}
    for s in lf_summary(L, y):
        assert 0 < s["coverage"] <= 1 and s["accuracy"] > 0.8
    mv = majority_vote(np.array([[1, 1, 0], [ABSTAIN, ABSTAIN, ABSTAIN], [0, ABSTAIN, 1]]))
    assert list(mv) == [1.0, 0.5, 0.5]


def test_label_model_estimates_accuracies():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 3000)
    accs = [0.95, 0.8, 0.65]
    L = np.stack([np.where(rng.random(3000) < a, y, 1 - y) for a in accs], 1)
    L[rng.random(L.shape) < 0.2] = ABSTAIN
    p, est = label_model(L)
    assert np.allclose(est, accs, atol=0.05)
    assert ((p > 0.5) == y).mean() > ((majority_vote(L) > 0.5) == y).mean() - 0.01


def test_soft_label_training_learns():
    texts, y = make_reviews(1500, seed=4)
    vec, X = bow(texts)
    clf = train_on_soft_labels(X, majority_vote(apply_lfs(texts)))
    assert clf.score(X, y) > 0.85


def test_active_learning_curve_shape():
    from sklearn.datasets import load_digits
    d = load_digits()
    c = active_learning(d.data[:600] / 16, d.target[:600], d.data[600:] / 16, d.target[600:], rounds=3)
    assert [n for n, _ in c] == [20, 30, 40, 50]


def test_imbalance_helpers():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.6, 0.7, 0.9])
    assert precision_recall_at(y, s, 0.5) == (2 / 3, 1.0)
    assert threshold_for_precision(y, s, 1.0) == 0.7
    assert prior_correction(np.array([0.5]), 1.0)[0] == pytest.approx(0.5)
    assert prior_correction(np.array([0.5]), 0.1)[0] == pytest.approx(0.1 / 1.1)
    X, yy = make_fraud(5000, seed=1)
    assert 0.005 < yy.mean() < 0.02
