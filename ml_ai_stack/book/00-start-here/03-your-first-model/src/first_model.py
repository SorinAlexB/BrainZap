"""The pieces of a first model, written out by hand (chapter 0.3)."""
from __future__ import annotations

import numpy as np

SHADES = " .:-=+*#%@"  # from blank (0) to full ink (16)


def digit_to_text(pixels: np.ndarray) -> str:
    """Draw an 8 x 8 digit image (values 0 to 16) as 8 lines of characters."""
    img = np.asarray(pixels, dtype=float).reshape(8, 8)
    idx = np.round(img / 16 * (len(SHADES) - 1)).astype(int)
    return "\n".join("".join(SHADES[i] * 2 for i in row).rstrip() for row in idx)


def majority_baseline(y_train: np.ndarray, n_predictions: int) -> np.ndarray:
    """Predict the most common training label for every example."""
    values, counts = np.unique(y_train, return_counts=True)
    return np.full(n_predictions, values[np.argmax(counts)])


def nearest_neighbor_predict(X_train: np.ndarray, y_train: np.ndarray,
                             X_new: np.ndarray) -> np.ndarray:
    """For each new row, copy the label of the closest training row.

    "Closest" means the smallest sum of squared pixel differences.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    # The idea: distances[i, j] = squared distance between new row i and
    # training row j, i.e. ((X_new[:, None, :] - X_train[None, :, :]) ** 2).sum(axis=2).
    # Done in chunks of 100 rows so the 3-D intermediate stays small (about 70 MB
    # instead of hundreds of MB for the whole test set at once).
    labels = np.empty(len(X_new), dtype=np.asarray(y_train).dtype)
    for start in range(0, len(X_new), 100):
        chunk = X_new[start:start + 100]
        distances = ((chunk[:, None, :] - X_train[None, :, :]) ** 2).sum(axis=2)
        labels[start:start + 100] = np.asarray(y_train)[distances.argmin(axis=1)]
    return labels


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of predictions that equal the true label."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("need two non-empty arrays of the same shape")
    return float((y_true == y_pred).mean())


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """counts[t, p] = how many examples with true label t were predicted as p."""
    counts = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        counts[t, p] += 1
    return counts
