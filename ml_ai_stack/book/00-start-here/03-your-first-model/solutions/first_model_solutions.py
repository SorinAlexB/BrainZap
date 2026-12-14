"""Reference solutions for the chapter 0.3 exercises.

Exercise 1 (written part). About 90% of the pictures are not a 0, so always
answering "not 0" already scores 0.900 on the book's split. The
nearest-neighbour model gets all 450 right (1.000): impressive next to 0.900,
and a reminder that a score means little without its baseline.

Exercise 2 (why 100%). Every training picture is in the stored training set,
at distance 0 from itself, so its nearest neighbour is itself and the copied
label is its own. (Two identical pictures with different labels would break
this; the digits data has none: all 1,797 rows are distinct.)

Exercise 4 (written part). On the book's split digit 8 gets 40 of 43
right (0.930) and 9 is hardest overall: 41 of 45 (0.911). Every other digit
except 3 (45 of 46) is perfect.

Exercise 5 (written part). Accuracy climbs steeply at first (about 0.52 with
10 pictures, 0.90 with 100) and then flattens near 0.98. The last points can
wobble up or down by a mistake or two: that is noise from which pictures
happen to be included, not a real drop.
"""
from __future__ import annotations

import numpy as np

from first_model import accuracy, majority_baseline, nearest_neighbor_predict


def zero_vs_rest(X_train, y_train, X_test, y_test) -> tuple[float, float]:
    """(baseline accuracy, 1-NN accuracy) for the yes/no task "is it a 0?"."""
    yb_train, yb_test = (np.asarray(y_train) == 0), (np.asarray(y_test) == 0)
    base = accuracy(yb_test, majority_baseline(yb_train, len(yb_test)))
    nn = accuracy(yb_test, nearest_neighbor_predict(X_train, yb_train, X_test))
    return base, nn


def train_accuracy_1nn(X_train, y_train) -> float:
    """Accuracy of 1-NN measured on its own training set."""
    return accuracy(y_train, nearest_neighbor_predict(X_train, y_train, X_train))


def k_nearest_predict(X_train, y_train, X_new, k: int) -> np.ndarray:
    """Majority vote among the k closest training rows; ties go to the smallest label."""
    if k < 1:
        raise ValueError("k must be at least 1")
    X_train, X_new = np.asarray(X_train, float), np.asarray(X_new, float)
    y_train = np.asarray(y_train)
    kk = min(k, len(X_train))
    nearest = np.empty((len(X_new), kk), dtype=int)
    for start in range(0, len(X_new), 100):  # chunks keep the 3-D intermediate small
        chunk = X_new[start:start + 100]
        d = ((chunk[:, None, :] - X_train[None, :, :]) ** 2).sum(axis=2)
        nearest[start:start + 100] = np.argsort(d, axis=1, kind="stable")[:, :kk]
    out = []
    for row in y_train[nearest]:
        labels, counts = np.unique(row, return_counts=True)  # labels come sorted
        out.append(labels[np.argmax(counts)])                # first maximum = smallest label
    return np.array(out)


def per_class_accuracy(cm: np.ndarray) -> np.ndarray:
    """For each true class, the fraction predicted correctly: diagonal / row sum."""
    cm = np.asarray(cm)
    return np.diag(cm) / cm.sum(axis=1)


def learning_curve_points(X_train, y_train, X_test, y_test, sizes, seed: int = 0) -> list[float]:
    """1-NN test accuracy when trained on the first n rows of a shuffled training set."""
    order = np.random.default_rng(seed).permutation(len(y_train))
    X_train, y_train = np.asarray(X_train)[order], np.asarray(y_train)[order]
    return [accuracy(y_test, nearest_neighbor_predict(X_train[:n], y_train[:n], X_test))
            for n in sizes]
