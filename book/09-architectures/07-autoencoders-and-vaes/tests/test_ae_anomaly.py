import numpy as np

from ae_anomaly import (compare_detectors, evaluate, one_class_split, pca_fit, pca_scores, pca_scores_by_reconstruction,
                        threshold_from_training)


def test_one_class_split_shapes_and_labels():
    X_tr, X_te, y = one_class_split(4, seed=0)
    assert X_tr.shape[1] == 64 and len(X_te) == len(y) and y.sum() == 100
    X, _ = __import__("sklearn.datasets", fromlist=["load_digits"]).load_digits(return_X_y=True)
    assert len(X_tr) + (y == 0).sum() == int((_ == 4).sum())


def test_pca_score_equals_distance_to_the_subspace():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 6)) @ rng.normal(size=(6, 6))
    mean, V = pca_fit(X, 2)
    s = pca_scores(X, mean, V)
    assert np.allclose(V @ V.T, np.eye(2), atol=1e-10)
    # by hand: remove the projection onto the two principal directions and take the squared norm
    by_hand = np.array([np.sum((x - mean - V.T @ (V @ (x - mean))) ** 2) for x in X])
    assert np.allclose(s, by_hand) and np.allclose(s, pca_scores_by_reconstruction(X, mean, V))
    assert s.min() >= -1e-9
    # full rank: everything is inside the subspace, the score is 0
    mean6, V6 = pca_fit(X, 6)
    assert np.allclose(pca_scores(X, mean6, V6), 0, atol=1e-8)


def test_detectors_separate_anomalies_and_threshold_percentile():
    res, scores, train_scores, y = compare_detectors(0, seed=0)
    for name in ("autoencoder", "PCA", "isolation forest"):
        assert res[name][0] > 0.95
    th = threshold_from_training(train_scores["PCA"], 95)
    assert abs((train_scores["PCA"] > th).mean() - 0.05) < 0.03
    assert (scores["PCA"][y == 1] > th).mean() > 0.9
    assert evaluate(np.array([0.1, 0.2, 0.9, 0.8]), np.array([0, 0, 1, 1])) == (1.0, 1.0)
