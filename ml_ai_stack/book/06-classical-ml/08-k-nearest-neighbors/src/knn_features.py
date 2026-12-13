"""k-NN as a feature engine: an out-of-fold neighbour-vote feature for another model (chapter 6.8)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from knn_scratch import KNNClassifier


def oof_knn_feature(X, y, k: int = 15, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """P(y = 1) among the k nearest neighbours, each row scored by a k-NN fitted on the OTHER folds.

    Plain (label-blind) K-fold, so the folds do not depend on y."""
    X, y = np.asarray(X, float), np.asarray(y)
    out = np.zeros(len(y))
    for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(X):
        out[te] = KNNClassifier(k).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def in_fold_knn_feature(X, y, k: int = 15) -> np.ndarray:
    """The leaky version: every row is its own nearest neighbour, so its label leaks into its feature."""
    return KNNClassifier(k).fit(X, y).predict_proba(np.asarray(X, float))[:, 1]


def with_feature(X, f) -> np.ndarray:
    return np.column_stack([np.asarray(X, float), np.asarray(f, float)])


def stacked_cv_auc(X, y, k: int = 15, n_splits: int = 5, seed: int = 0, leaky: bool = False) -> tuple[float, float]:
    """(base logistic AUC, logistic + k-NN feature AUC), both from honest outer folds.

    Inside each outer training set the feature is built out-of-fold (or in-fold if leaky=True);
    outer test rows get the feature from a k-NN fitted on the whole outer training set.
    """
    X, y = np.asarray(X, float), np.asarray(y)
    base, stack = [], []
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed + 100).split(X, y):
        lr = LogisticRegression().fit(X[tr], y[tr])
        base.append(roc_auc_score(y[te], lr.predict_proba(X[te])[:, 1]))
        f_tr = in_fold_knn_feature(X[tr], y[tr], k) if leaky else oof_knn_feature(X[tr], y[tr], k, seed=seed)
        f_te = KNNClassifier(k).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        lr2 = LogisticRegression().fit(with_feature(X[tr], f_tr), y[tr])
        stack.append(roc_auc_score(y[te], lr2.predict_proba(with_feature(X[te], f_te))[:, 1]))
    return float(np.mean(base)), float(np.mean(stack))


def training_auc(X, y, f) -> float:
    """AUC on the rows the logistic model was fitted to, with feature column f appended."""
    Z = with_feature(X, f)
    return float(roc_auc_score(y, LogisticRegression().fit(Z, y).predict_proba(Z)[:, 1]))
