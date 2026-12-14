"""AdaBoost (discrete / SAMME for two classes) with decision stumps, from scratch (chapter 6.12).

Labels are -1 / +1 inside the algorithm. Each round:
    fit a stump h to the weighted data, eps = weighted error,
    alpha = 0.5 * ln((1 - eps) / eps),
    w_i <- w_i * exp(-alpha * y_i * h(x_i)), then normalise;
final prediction: sign(sum_m alpha_m h_m(x)).
"""
from __future__ import annotations

import numpy as np


def fit_stump(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[int, float, int, float]:
    """Best one-split rule under weights w: predict `sign` where x_j <= t, else -sign.

    Returns (feature j, threshold t, sign, weighted error). Thresholds are midpoints between sorted values.
    """
    best = (0, 0.0, 1, np.inf)
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        xs, ys, ws = X[order, j], y[order], w[order]
        # weighted error of "predict +1 on the left" for a split after position i
        err_left_pos = np.cumsum(ws * (ys == -1)) + (np.sum(ws * (ys == 1)) - np.cumsum(ws * (ys == 1)))
        valid = np.r_[xs[1:] > xs[:-1], False]
        for sign, err in ((1, err_left_pos), (-1, w.sum() - err_left_pos)):
            e = np.where(valid, err, np.inf)
            i = int(np.argmin(e))
            if e[i] < best[3]:
                best = (j, float((xs[i] + xs[i + 1]) / 2), sign, float(e[i]))
    return best


def stump_predict(X: np.ndarray, j: int, t: float, sign: int) -> np.ndarray:
    return np.where(X[:, j] <= t, sign, -sign)


class AdaBoostScratch:
    def __init__(self, n_rounds: int = 50):
        self.n_rounds = n_rounds

    def fit(self, X, y01) -> "AdaBoostScratch":
        X = np.asarray(X, float)
        y = 2 * np.asarray(y01) - 1
        n = len(y)
        w = np.full(n, 1.0 / n)
        self.stumps_, self.alphas_, self.errors_, self.weights_ = [], [], [], [w.copy()]
        for _ in range(self.n_rounds):
            j, t, s, _ = fit_stump(X, y, w)
            h = stump_predict(X, j, t, s)
            eps = float(np.sum(w * (h != y)) / w.sum())
            eps = min(max(eps, 1e-12), 1 - 1e-12)
            alpha = 0.5 * np.log((1 - eps) / eps)
            w = w * np.exp(-alpha * y * h)
            w = w / w.sum()
            self.stumps_.append((j, t, s)), self.alphas_.append(alpha)
            self.errors_.append(eps), self.weights_.append(w.copy())
            if eps >= 0.5:
                break
        return self

    def decision_function(self, X, rounds: int | None = None) -> np.ndarray:
        X = np.asarray(X, float)
        m = len(self.alphas_) if rounds is None else rounds
        return sum(a * stump_predict(X, *s) for a, s in zip(self.alphas_[:m], self.stumps_[:m]))

    def predict(self, X, rounds: int | None = None) -> np.ndarray:
        return (self.decision_function(X, rounds) > 0).astype(int)


def exp_loss_of_alpha(alpha: float, y: np.ndarray, h: np.ndarray, w: np.ndarray) -> float:
    """sum_i w_i exp(-alpha y_i h_i): the exponential loss when stump h joins the model with weight alpha."""
    return float(np.sum(w * np.exp(-alpha * y * h)))
