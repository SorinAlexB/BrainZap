"""Attacks on training data and on the model itself (chapter 16.1, step 6).

flip_labels               change the labels of chosen training rows
add_trigger               stamp a fixed square patch onto 8 x 8 images (a backdoor trigger)
backdoor_poison           add the trigger to a fraction of rows and relabel them to the target class
attack_success_rate       share of triggered non-target images classified as the target
extract_from_labels       train a surrogate softmax regression on (query, label) pairs
extract_from_probabilities  recover a softmax regression exactly from its probability outputs
agreement                 share of inputs on which two predictors give the same class
one_nn_predict            1-nearest-neighbour regression, which returns a training target verbatim
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from adversarial import predict, train_softmax


def flip_labels(y: np.ndarray, rows: np.ndarray, new_label: int) -> np.ndarray:
    out = y.copy()
    out[rows] = new_label
    return out


def add_trigger(X: np.ndarray, size: int = 2, value: float = 1.0) -> np.ndarray:
    """Set the bottom-right size x size pixels of 8 x 8 images (rows of length 64) to `value`."""
    Z = np.array(X, dtype=float).reshape(-1, 8, 8)
    Z[:, 8 - size:, 8 - size:] = value
    return Z.reshape(-1, 64)


def backdoor_poison(X: np.ndarray, y: np.ndarray, fraction: float, target: int,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_poisoned, y_poisoned, poisoned_rows): a random fraction gets the trigger and the target label."""
    rows = rng.choice(len(y), int(round(fraction * len(y))), replace=False)
    Xp, yp = X.copy(), y.copy()
    if len(rows):
        Xp[rows] = add_trigger(X[rows])
        yp[rows] = target
    return Xp, yp, rows


def attack_success_rate(predict_fn: Callable[[np.ndarray], np.ndarray], X: np.ndarray, y: np.ndarray,
                        target: int) -> float:
    """Among test images whose true class is not the target, the share classified as target once triggered."""
    keep = y != target
    return float(np.mean(predict_fn(add_trigger(X[keep])) == target))


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.asarray(a) == np.asarray(b)))


def extract_from_labels(victim_label: Callable[[np.ndarray], np.ndarray], n_queries: int, n_features: int,
                        n_classes: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Query the victim on uniform random inputs, keep only its answers (class ids), fit a softmax regression."""
    Z = rng.uniform(0.0, 1.0, size=(n_queries, n_features))
    return train_softmax(Z, victim_label(Z), k=n_classes, epochs=3000, lr=1.0, l2=1e-4)


def extract_from_probabilities(victim_proba: Callable[[np.ndarray], np.ndarray], n_queries: int, n_features: int,
                               rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Recover (W, b) of a softmax regression, up to a per-input constant, from its probability vectors.

    For a softmax model log p_c - log p_0 = (w_c - w_0) . x + (b_c - b_0): linear in the unknowns, so
    n_features + 1 generic queries determine them (more queries are averaged by least squares).
    The returned scores z_c = (w_c - w_0) . x + (b_c - b_0) have the same argmax as the victim's.
    """
    Z = rng.uniform(0.0, 1.0, size=(n_queries, n_features))
    P = victim_proba(Z)
    L = np.log(P) - np.log(P[:, [0]])
    A = np.c_[Z, np.ones(n_queries)]
    sol, *_ = np.linalg.lstsq(A, L, rcond=None)
    return sol[:n_features], sol[n_features]


def one_nn_predict(X_train: np.ndarray, y_train: np.ndarray, X_query: np.ndarray) -> np.ndarray:
    """Target of the nearest training row (Euclidean distance)."""
    d = ((np.atleast_2d(X_query)[:, None, :] - X_train[None, :, :]) ** 2).sum(axis=2)
    return y_train[d.argmin(axis=1)]
