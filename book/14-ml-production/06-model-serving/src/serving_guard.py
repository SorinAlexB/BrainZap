"""Runtime guards for a served model (chapter 14.6, step 10).

FeatureRanges       per-feature ranges learned on training data
JointGuard          Mahalanobis distance to the training cloud: catches new combinations of familiar values
conformal_quantile  the finite-sample quantile used by split conformal prediction
ConformalRegressor  prediction intervals from absolute residuals on a calibration set
ConformalClassifier prediction sets from 1 - p(true class) on a calibration set
GuardedModel        normal / degraded / off states driven by the recent share of out-of-domain requests
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Callable

import numpy as np


class FeatureRanges:
    """Flags a feature value outside [min - margin * span, max + margin * span] of the training data."""

    def __init__(self, margin: float = 0.05):
        self.margin = margin

    def fit(self, X: np.ndarray) -> "FeatureRanges":
        X = np.asarray(X, dtype=float)
        span = X.max(axis=0) - X.min(axis=0)
        self.lo = X.min(axis=0) - self.margin * span
        self.hi = X.max(axis=0) + self.margin * span
        return self

    def outside(self, x: np.ndarray) -> list[int]:
        """Indices of the features of one request that lie outside the learned range."""
        x = np.asarray(x, dtype=float)
        return [int(j) for j in np.flatnonzero((x < self.lo) | (x > self.hi))]


class JointGuard:
    """Mahalanobis distance sqrt((x - m)' S^-1 (x - m)) to the training mean m with covariance S.

    The threshold is a high quantile of the training points' own distances, so about
    (1 - quantile) of normal requests are flagged by construction.
    """

    def __init__(self, quantile: float = 0.995):
        self.quantile = quantile

    def fit(self, X: np.ndarray) -> "JointGuard":
        X = np.asarray(X, dtype=float)
        self.mean = X.mean(axis=0)
        self.prec = np.linalg.pinv(np.cov(X, rowvar=False))
        self.threshold = float(np.quantile(self.distance(X), self.quantile))
        return self

    def distance(self, X: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(np.asarray(X, dtype=float)) - self.mean
        return np.sqrt(np.einsum("ij,jk,ik->i", d, self.prec, d))

    def is_novel(self, x: np.ndarray) -> bool:
        return bool(self.distance(x)[0] > self.threshold)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score; infinity when there are too few scores for this alpha."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = math.ceil((len(s) + 1) * (1 - alpha))
    return float("inf") if k > len(s) else float(s[k - 1])


class ConformalRegressor:
    """Split conformal intervals: prediction +- q, where q is the quantile of |y - prediction| on calibration data."""

    def __init__(self, predict: Callable[[np.ndarray], np.ndarray]):
        self.predict = predict

    def calibrate(self, X_cal: np.ndarray, y_cal: np.ndarray, alpha: float) -> "ConformalRegressor":
        self.alpha = alpha
        self.q = conformal_quantile(np.abs(np.asarray(y_cal) - self.predict(X_cal)), alpha)
        return self

    def interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.predict(X)
        return p - self.q, p + self.q


class ConformalClassifier:
    """Split conformal sets: every class whose score 1 - p(class) is at most the calibration quantile."""

    def calibrate(self, proba_cal: np.ndarray, y_cal: np.ndarray, alpha: float) -> "ConformalClassifier":
        self.alpha = alpha
        self.q = conformal_quantile(1 - proba_cal[np.arange(len(y_cal)), y_cal], alpha)
        return self

    def sets(self, proba: np.ndarray) -> list[np.ndarray]:
        return [np.flatnonzero(1 - p <= self.q) for p in np.atleast_2d(proba)]


class GuardedModel:
    """Wraps a model with a domain check and a fallback. State machine on the recent out-of-domain share:

    normal   -> degraded when the share reaches `degrade_at`, -> off when it reaches `off_at`
    degraded -> off at `off_at`, back to normal when the share falls to `recover_at`
    off      -> back to normal when the share falls to `recover_at`
    The domain check keeps running in every state, which is how the model can come back.
    """

    def __init__(self, model: Callable[[np.ndarray], float], in_domain: Callable[[np.ndarray], bool],
                 fallback: Callable[[np.ndarray], float], window: int = 50, degrade_at: float = 0.2,
                 off_at: float = 0.6, recover_at: float = 0.1):
        if not recover_at < degrade_at < off_at:
            raise ValueError("need recover_at < degrade_at < off_at")
        self.model, self.in_domain, self.fallback = model, in_domain, fallback
        self.degrade_at, self.off_at, self.recover_at = degrade_at, off_at, recover_at
        self.flags: deque[bool] = deque(maxlen=window)
        self.state = "normal"

    def share(self) -> float:
        return sum(self.flags) / len(self.flags) if self.flags else 0.0

    def predict(self, x: np.ndarray) -> dict[str, Any]:
        self.flags.append(not self.in_domain(x))
        s = self.share()
        if s >= self.off_at:
            self.state = "off"
        elif self.state == "normal" and s >= self.degrade_at:
            self.state = "degraded"
        elif self.state != "normal" and s <= self.recover_at:
            self.state = "normal"
        elif self.state == "off" and s < self.off_at:
            self.state = "degraded"
        out: dict[str, Any] = {"state": self.state, "ood_share": round(s, 3)}
        if self.state == "normal":
            out["value"] = float(self.model(x))
        elif self.state == "degraded":
            out["value"] = float(self.fallback(x))
            out["warning"] = "fallback rule in use"
        else:
            out["value"] = None
            out["error"] = "model switched off"
        return out
