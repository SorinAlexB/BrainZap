"""Retraining cadence under label lag, and online learning's order dependence (chapter 15.22, step 7b)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier

from mlpat_continued_eval import make_drifting_data


def make_stream(days: int, per_day: int, deg_per_day: float, seed: int = 1000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Days of data whose decision boundary rotates by `deg_per_day` degrees a day."""
    xs, ys, ds = [], [], []
    for d in range(days):
        x, y = make_drifting_data(per_day, deg_per_day * d, seed + d)
        xs.append(x); ys.append(y); ds.append(np.full(per_day, d))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(ds)


def mean_accuracy(every: int, lag: int, X: np.ndarray, y: np.ndarray, day: np.ndarray, window: int = 21) -> float:
    """Mean daily accuracy of a deployed model that is retrained every `every` days.

    At a retraining day t the only labels available are those of days up to t - lag (the outcome of a day-d request
    arrives on day d + lag); the model is fitted on the last `window` days among them and serves until the next
    retraining. Accuracy is scored on each day's own data, from the first day a model exists.
    """
    first = lag + window
    model, acc = None, []
    for t in range(first, int(day.max()) + 1):
        if model is None or (t - first) % every == 0:
            rows = (day > t - lag - window) & (day <= t - lag)
            model = LogisticRegression().fit(X[rows], y[rows])
        today = day == t
        acc.append(model.score(X[today], y[today]))
    return float(np.mean(acc))


def online_fit(X: np.ndarray, y: np.ndarray, order: np.ndarray, batch: int = 50, seed: int = 0) -> SGDClassifier:
    """Logistic regression by stochastic gradient descent over a stream, one `partial_fit` call per batch of the stream."""
    clf = SGDClassifier(loss="log_loss", alpha=1e-3, learning_rate="constant", eta0=0.05, random_state=seed)
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        clf.partial_fit(X[idx], y[idx], classes=[0, 1])
    return clf
