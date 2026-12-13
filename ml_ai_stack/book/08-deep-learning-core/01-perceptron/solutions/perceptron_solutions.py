"""Reference solutions for the chapter 8.1 exercises.

Exercise 1 (why NAND). NAND is functionally complete: NOT a = NAND(a, a),
AND = NOT(NAND), OR(a, b) = NAND(NOT a, NOT b). Every Boolean function is a
circuit of NAND gates, and each gate is one threshold unit, so a deep enough
network of perceptrons computes any Boolean function. The hard part, which a
single-layer learning rule cannot do, is learning the hidden gates.

Exercise 2 (learning rate). Induction on the updates. With w0 = 0, the
weights after any sequence of updates are eta * sum(errors_i * x_i), and the
bias eta * sum(errors_i). If the run with eta matches eta * (run with eta=1) so
far, every score is eta times the eta=1 score, so it has the same sign (eta > 0),
the same prediction, and the same error, and the next update keeps the match.
Since step(z) only looks at the sign, predictions and mistakes are identical.
In floating point the scaling is exact only for powers of two; for other eta a
score that is exactly 0 with eta = 1 can round to a tiny negative number, so
the numerical check uses powers of two on real-valued data.

Exercise 4. The product x1 * x2 is enough: XOR(x1, x2) = x1 + x2 - 2 x1 x2,
so the unit with weights (1, 1, -2) and bias -0.5 separates the data in the
features (x1, x2, x1 x2).

Exercise 5 (scaling). The bound grows like 1 / margin^2; observed mistake
counts grow as the margin shrinks too, but usually stay far below the bound.
"""
from __future__ import annotations

import numpy as np

from perceptron_scratch import Perceptron, heaviside, mistake_bound, sign_perceptron_epochs


def gate_weights() -> dict[str, tuple[np.ndarray, float]]:
    """Hand-set (w, b) for four 2-input gates."""
    return {
        "AND": (np.array([1.0, 1.0]), -1.5),
        "OR": (np.array([1.0, 1.0]), -0.5),
        "NAND": (np.array([-1.0, -1.0]), 1.5),
        "NOR": (np.array([-1.0, -1.0]), 0.5),
    }


def same_mistakes_for_any_lr(X: np.ndarray, y: np.ndarray, lrs: list[float]) -> bool:
    """True if every learning rate gives eta * (eta=1 weights) and the same mistakes."""
    base = Perceptron(X.shape[1], lr=1.0).fit(X, y, max_epochs=20)
    for lr in lrs:
        p = Perceptron(X.shape[1], lr=lr).fit(X, y, max_epochs=20)
        if p.mistakes_per_epoch != base.mistakes_per_epoch:
            return False
        if not (np.allclose(p.w, lr * base.w) and np.isclose(p.b, lr * base.b)):
            return False
    return True


def ovr_perceptron(X: np.ndarray, y: np.ndarray, epochs: int) -> tuple[np.ndarray, np.ndarray]:
    """One +-1 perceptron per class, each trained on all data in order."""
    classes = np.unique(y)
    W = np.zeros((len(classes), X.shape[1]))
    B = np.zeros(len(classes))
    for k, c in enumerate(classes):
        W[k], B[k] = sign_perceptron_epochs(X, np.where(y == c, 1, -1), epochs)
    return W, B


def ovr_predict(X: np.ndarray, W: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Index of the class with the largest score."""
    return np.argmax(np.asarray(X, dtype=float) @ W.T + B, axis=1)


def xor_features(X: np.ndarray) -> np.ndarray:
    """(x1, x2) -> (x1, x2, x1 * x2)."""
    X = np.asarray(X, dtype=float)
    return np.column_stack([X, X[:, 0] * X[:, 1]])


def make_separable(n: int, margin: float, seed: int):
    """n points in [-1, 1]^2 at distance >= margin from a random unit-norm line.

    Returns (X, y_pm, w_star, b_star) with ||(w_star, b_star)|| = 1.
    """
    rng = np.random.default_rng(seed)
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    w_star, b_star = u[:2], u[2]
    pts = []
    while len(pts) < n:
        x = rng.uniform(-1, 1, size=2)
        if abs(x @ w_star + b_star) >= margin * np.linalg.norm(w_star):
            pts.append(x)
    X = np.array(pts)
    y = np.where(X @ w_star + b_star > 0, 1, -1)
    return X, y, w_star, b_star


def mistakes_until_converged(X: np.ndarray, y_pm: np.ndarray, max_epochs: int = 10_000) -> int:
    """Total mistakes of the +-1 perceptron (eta = 1) until a clean epoch."""
    w, b, total = np.zeros(X.shape[1]), 0.0, 0
    for _ in range(max_epochs):
        mistakes = 0
        for xi, yi in zip(X, y_pm):
            if yi * (xi @ w + b) <= 0:
                w, b, mistakes = w + yi * xi, b + yi, mistakes + 1
        total += mistakes
        if mistakes == 0:
            return total
    raise RuntimeError("did not converge")


def bound_holds(n: int, margin: float, seed: int) -> tuple[int, float]:
    """Return (mistakes, Novikoff bound) for one random separable dataset."""
    X, y, w_star, b_star = make_separable(n, margin, seed)
    return mistakes_until_converged(X, y), mistake_bound(X, y, w_star, b_star)


__all__ = ["gate_weights", "same_mistakes_for_any_lr", "ovr_perceptron", "ovr_predict",
           "xor_features", "make_separable", "mistakes_until_converged", "bound_holds", "heaviside"]
