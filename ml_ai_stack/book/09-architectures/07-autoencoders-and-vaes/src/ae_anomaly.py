"""Anomaly detection by reconstruction error (chapter 9.7): an autoencoder and PCA trained on one digit class,
scored against an isolation forest."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from ae_variants import TiedAutoencoder, fit_reconstruction


def one_class_split(normal: int, seed: int = 0, n_anomalies: int = 100, train_fraction: float = 0.7):
    """Digits scaled to [0, 1]. The training set is a fraction of one digit class (the 'normal' data); the test set
    is the rest of that class plus `n_anomalies` random images of the other nine classes.
    Returns (X_train, X_test, y_test) with y_test = 1 for anomalies."""
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(np.flatnonzero(y == normal))
    n_tr = int(train_fraction * len(idx))
    others = rng.choice(np.flatnonzero(y != normal), n_anomalies, replace=False)
    X_test = np.concatenate([X[idx[n_tr:]], X[others]])
    y_test = np.concatenate([np.zeros(len(idx) - n_tr), np.ones(n_anomalies)]).astype(int)
    return X[idx[:n_tr]], X_test, y_test


def pca_fit(X: np.ndarray, k: int):
    mean = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mean, full_matrices=False)
    return mean, Vt[:k]


def pca_scores(X: np.ndarray, mean: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Squared distance of each row to the principal subspace: |x - mean|^2 - |V (x - mean)|^2 (V has orthonormal rows)."""
    Z = X - mean
    return (Z ** 2).sum(1) - ((Z @ V.T) ** 2).sum(1)


def pca_scores_by_reconstruction(X: np.ndarray, mean: np.ndarray, V: np.ndarray) -> np.ndarray:
    """The same score as the squared reconstruction error |x - (mean + V^T V (x - mean))|^2."""
    recon = mean + (X - mean) @ V.T @ V
    return ((X - recon) ** 2).sum(1)


def ae_scores(model: torch.nn.Module, X: np.ndarray) -> np.ndarray:
    """Sum of squared pixel errors per image."""
    Xt = torch.as_tensor(X)
    with torch.no_grad():
        return ((model(Xt) - Xt) ** 2).sum(1).numpy()


def fit_ae(X_train: np.ndarray, hidden: int = 8, epochs: int = 150, seed: int = 0):
    return fit_reconstruction(TiedAutoencoder(64, hidden, tied=False), X_train, epochs=epochs, seed=seed)


def evaluate(scores: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """(ROC-AUC, average precision) with anomalies as the positive class and a higher score = more anomalous."""
    return float(roc_auc_score(y_true, scores)), float(average_precision_score(y_true, scores))


def compare_detectors(normal: int, seed: int = 0, k: int = 8):
    """AUC and AP of an AE (code size k), PCA (k components) and an isolation forest, trained on one class only."""
    X_tr, X_te, y_te = one_class_split(normal, seed)
    ae = fit_ae(X_tr, hidden=k, seed=seed)
    mean, V = pca_fit(X_tr, k)
    forest = IsolationForest(n_estimators=200, random_state=seed).fit(X_tr)
    scores = {"autoencoder": ae_scores(ae, X_te), "PCA": pca_scores(X_te, mean, V), "isolation forest": -forest.score_samples(X_te)}
    train_scores = {"autoencoder": ae_scores(ae, X_tr), "PCA": pca_scores(X_tr, mean, V)}
    return {name: evaluate(s, y_te) for name, s in scores.items()}, scores, train_scores, y_te


def threshold_from_training(train_scores: np.ndarray, percentile: float = 95.0) -> float:
    """Flag a test image if its score exceeds this percentile of the (normal) training scores."""
    return float(np.percentile(train_scores, percentile))
