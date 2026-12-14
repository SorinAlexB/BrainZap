"""Classification and regression metrics from scratch (chapter 6.6).

Conventions follow scikit-learn: confusion matrices have true labels in rows
and predicted labels in columns; for binary problems the positive class is 1;
scores are "higher means more likely positive".
"""
from __future__ import annotations

import numpy as np


# ---------- labels -> counts ----------

def confusion_matrix_scratch(y_true, y_pred, labels=None) -> np.ndarray:
    """C[i, j] = number of examples with true label labels[i] predicted as labels[j]."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = np.unique(np.concatenate([y_true, y_pred])) if labels is None else np.asarray(labels)
    index = {lab: k for k, lab in enumerate(labels.tolist())}
    C = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if t in index and p in index:
            C[index[t], index[p]] += 1
    return C


def binary_counts(y_true, y_pred, pos_label=1) -> tuple[int, int, int, int]:
    """(TP, FP, FN, TN) for one positive class."""
    t = np.asarray(y_true) == pos_label
    p = np.asarray(y_pred) == pos_label
    return int(np.sum(t & p)), int(np.sum(~t & p)), int(np.sum(t & ~p)), int(np.sum(~t & ~p))


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def precision_recall_fbeta(y_true, y_pred, beta: float = 1.0, average: str = "binary",
                           pos_label=1) -> tuple[float, float, float]:
    """Precision, recall and F-beta.

    average="binary": for pos_label only. "macro": unweighted mean over classes.
    "weighted": mean weighted by class support. "micro": pool all classes'
    counts first (for single-label problems this equals accuracy).
    Undefined ratios (0/0) count as 0, as in scikit-learn's default.
    """
    def fb(p, r):
        return _safe_div((1 + beta ** 2) * p * r, beta ** 2 * p + r)

    if average == "binary":
        tp, fp, fn, _ = binary_counts(y_true, y_pred, pos_label)
        p, r = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
        return p, r, fb(p, r)
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    counts = np.array([binary_counts(y_true, y_pred, lab)[:3] for lab in labels])  # tp, fp, fn
    if average == "micro":
        tp, fp, fn = counts.sum(axis=0)
        p, r = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
        return p, r, fb(p, r)
    ps = np.array([_safe_div(tp, tp + fp) for tp, fp, _ in counts])
    rs = np.array([_safe_div(tp, tp + fn) for tp, _, fn in counts])
    fs = np.array([fb(p, r) for p, r in zip(ps, rs)])
    if average == "macro":
        return float(ps.mean()), float(rs.mean()), float(fs.mean())
    if average == "weighted":
        support = counts[:, 0] + counts[:, 2]
        wts = support / support.sum()
        return float(ps @ wts), float(rs @ wts), float(fs @ wts)
    raise ValueError(f"unknown average {average!r}")


# ---------- scores -> curves ----------

def roc_curve_scratch(y_true, score) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """False- and true-positive rates for every distinct threshold.

    Sort by score, descending; walking down the list and lowering the threshold
    past each distinct score adds that score's examples to "predicted
    positive". The first point (0, 0) uses threshold +inf.
    """
    y = np.asarray(y_true) == 1
    s = np.asarray(score, float)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    last_of_run = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]   # index of the last tie
    tps = np.cumsum(y)[last_of_run]
    fps = (last_of_run + 1) - tps
    tpr = np.r_[0, tps] / y.sum()
    fpr = np.r_[0, fps] / (~y).sum()
    return fpr, tpr, np.r_[np.inf, s[last_of_run]]


def auc_trapezoid(x: np.ndarray, y: np.ndarray) -> float:
    """Area under a piecewise-linear curve through the points (x, y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))


def roc_auc_rank(y_true, score) -> float:
    """AUC as P(score of a random positive > score of a random negative), ties count 1/2.

    Computed from ranks (the Mann-Whitney U statistic) in O(n log n).
    """
    y = np.asarray(y_true) == 1
    s = np.asarray(score, float)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    # average rank (1-based) within each group of tied scores
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_s)) + 1]
    ends = np.r_[starts[1:], len(s)]
    for a, b in zip(starts, ends):
        ranks[order[a:b]] = (a + 1 + b) / 2
    n_pos, n_neg = y.sum(), (~y).sum()
    u = ranks[y].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def roc_auc_pairs(y_true, score) -> float:
    """AUC by comparing every positive with every negative: O(n_pos * n_neg), for checking."""
    y = np.asarray(y_true) == 1
    s = np.asarray(score, float)
    diff = s[y][:, None] - s[~y][None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def precision_recall_curve_scratch(y_true, score) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision and recall at each distinct threshold, highest threshold first.

    Ends with the conventional point (recall 0, precision 1), like scikit-learn,
    but ordered by decreasing threshold (scikit-learn returns the reverse order).
    """
    y = np.asarray(y_true) == 1
    s = np.asarray(score, float)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(y)[last]
    predicted_pos = last + 1
    precision = tps / predicted_pos
    recall = tps / y.sum()
    return np.r_[1.0, precision], np.r_[0.0, recall], np.r_[np.inf, s[last]]


def average_precision_scratch(y_true, score) -> float:
    """AP = sum over thresholds of (R_k - R_{k-1}) * P_k: the step-function area under the PR curve."""
    precision, recall, _ = precision_recall_curve_scratch(y_true, score)
    return float(np.sum(np.diff(recall) * precision[1:]))


# ---------- probabilities ----------

def log_loss_scratch(y_true, p, eps: float = 1e-15) -> float:
    """Mean binary cross-entropy; probabilities are clipped to [eps, 1 - eps]."""
    y = np.asarray(y_true, float)
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_score_scratch(y_true, p) -> float:
    """Mean squared difference between predicted probability and the 0/1 outcome."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y_true, float)) ** 2))


def calibration_bins(y_true, p, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-width bins on [0, 1]: (fraction of positives, mean predicted p, count), non-empty bins only.

    A value exactly on an inner edge goes to the lower bin, as in
    sklearn.calibration.calibration_curve(strategy="uniform").
    """
    y = np.asarray(y_true, float)
    p = np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    ids = np.searchsorted(edges[1:-1], p)       # side="left"
    count = np.bincount(ids, minlength=n_bins)
    sum_y = np.bincount(ids, weights=y, minlength=n_bins)
    sum_p = np.bincount(ids, weights=p, minlength=n_bins)
    nz = count > 0
    return sum_y[nz] / count[nz], sum_p[nz] / count[nz], count[nz]


def expected_calibration_error(y_true, p, n_bins: int = 10) -> float:
    """ECE: average over bins of |fraction positive - mean p|, weighted by bin size."""
    frac, mean_p, count = calibration_bins(y_true, p, n_bins)
    return float(np.sum(count * np.abs(frac - mean_p)) / count.sum())


# ---------- regression ----------

def regression_report(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE and R^2."""
    y, yhat = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y - yhat
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
    }


# ---------- multilabel metrics ----------

def hamming_loss_scratch(Y_true, Y_pred) -> float:
    """Fraction of individual label slots that are wrong (rows x labels)."""
    return float(np.mean(np.asarray(Y_true) != np.asarray(Y_pred)))


def subset_accuracy(Y_true, Y_pred) -> float:
    """Fraction of rows where every label is right (exact match of the whole label vector)."""
    return float(np.mean(np.all(np.asarray(Y_true) == np.asarray(Y_pred), axis=1)))


def make_chain_labels(n: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two labels on 2-D inputs: A = [x1 > 0] and B = [x1 > 0 or x2 > 0].

    A is linearly separable. B alone is not (it is a union of half-planes), but given A
    it is: B = 1 whenever A = 1, and otherwise B = [x2 > 0]. So a classifier chain that
    predicts A first can use it to predict B with a linear model.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    A = (X[:, 0] > 0).astype(int)
    B = ((X[:, 0] > 0) | (X[:, 1] > 0)).astype(int)
    return X, np.column_stack([A, B])


def undersample_majority(X, y, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Keep every minority example and an equal-sized random subset of the majority class.

    Returns (X_bal, y_bal) with exactly equal class counts, in shuffled order."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    k = counts.min()
    keep = np.concatenate([rng.choice(np.flatnonzero(y == c), size=k, replace=False) for c in classes])
    rng.shuffle(keep)
    return np.asarray(X)[keep], y[keep]


def prior_shift_correct(p, sampled_rate: float, true_rate: float, eps: float = 1e-12) -> np.ndarray:
    """Turn probabilities learned at base rate `sampled_rate` into probabilities at `true_rate`.

    odds_true = odds_model * [true/(1-true)] / [sampled/(1-sampled)]. Monotone in p, so AUC is unchanged."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    odds = p / (1 - p) * (true_rate / (1 - true_rate)) / (sampled_rate / (1 - sampled_rate))
    return odds / (1 + odds)
