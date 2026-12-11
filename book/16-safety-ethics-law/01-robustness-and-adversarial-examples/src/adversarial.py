"""FGSM, PGD and adversarial training for a softmax-regression classifier, in NumPy.

The model is p = softmax(X @ W + b). Inputs live in the box [lo, hi] (pixel range).
All attacks are L-infinity attacks: every pixel moves by at most eps.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

GradFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax, stable for large logits."""
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def one_hot(y: np.ndarray, k: int) -> np.ndarray:
    """(n,) integer labels -> (n, k) one-hot matrix."""
    out = np.zeros((len(y), k))
    out[np.arange(len(y)), y] = 1.0
    return out


def cross_entropy(W: np.ndarray, b: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-example cross-entropy loss of softmax regression."""
    z = X @ W + b
    z = z - z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -log_p[np.arange(len(y)), y]


def input_gradient(W: np.ndarray, b: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gradient of each example's cross-entropy with respect to its input: (p - onehot(y)) @ W.T."""
    p = softmax(X @ W + b)
    return (p - one_hot(y, W.shape[1])) @ W.T


def predict(W: np.ndarray, b: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Predicted class for each row of X."""
    return np.argmax(X @ W + b, axis=1)


def accuracy(W: np.ndarray, b: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Fraction of rows classified correctly."""
    return float(np.mean(predict(W, b, X) == y))


def fgsm(X: np.ndarray, y: np.ndarray, grad_fn: GradFn, eps: float,
         lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Fast gradient sign method: one step of size eps along sign(grad), clipped to [lo, hi]."""
    return np.clip(X + eps * np.sign(grad_fn(X, y)), lo, hi)


def project_linf(X_adv: np.ndarray, X: np.ndarray, eps: float,
                 lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Project onto {x' : |x' - x|_inf <= eps} intersected with the box [lo, hi]."""
    return np.clip(np.clip(X_adv, X - eps, X + eps), lo, hi)


def pgd(X: np.ndarray, y: np.ndarray, grad_fn: GradFn, eps: float, alpha: float,
        steps: int, rng: np.random.Generator | None = None,
        lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Projected gradient descent (on the loss, i.e. ascent) inside the L-inf ball.

    Starts at a uniform random point in the ball when rng is given (Madry et al.),
    otherwise at X itself.
    """
    X_adv = X.copy()
    if rng is not None:
        X_adv = project_linf(X + rng.uniform(-eps, eps, size=X.shape), X, eps, lo, hi)
    for _ in range(steps):
        X_adv = X_adv + alpha * np.sign(grad_fn(X_adv, y))
        X_adv = project_linf(X_adv, X, eps, lo, hi)
    return X_adv


def train_softmax(X: np.ndarray, y: np.ndarray, k: int, epochs: int = 300, lr: float = 0.5,
                  l2: float = 1e-3, adv_eps: float = 0.0, adv_steps: int = 0,
                  seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Full-batch gradient descent on mean cross-entropy + l2 * |W|^2 / 2.

    If adv_eps > 0, every epoch first replaces the batch by adversarial examples
    against the current weights (FGSM if adv_steps == 0, else PGD with adv_steps
    steps of size 2.5 * adv_eps / adv_steps), which is adversarial training.
    """
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    W = rng.normal(0, 0.01, size=(d, k))
    b = np.zeros(k)
    Y = one_hot(y, k)
    for _ in range(epochs):
        Xb = X
        if adv_eps > 0:
            g = lambda Z, t: input_gradient(W, b, Z, t)  # noqa: E731
            if adv_steps == 0:
                Xb = fgsm(X, y, g, adv_eps)
            else:
                Xb = pgd(X, y, g, adv_eps, 2.5 * adv_eps / adv_steps, adv_steps, rng)
        P = softmax(Xb @ W + b)
        G = (P - Y) / len(y)
        W -= lr * (Xb.T @ G + l2 * W)
        b -= lr * G.sum(axis=0)
    return W, b


def robust_accuracy(W: np.ndarray, b: np.ndarray, X: np.ndarray, y: np.ndarray, eps: float,
                    steps: int = 20, seed: int = 0) -> float:
    """Accuracy under a PGD attack with step size 2.5 * eps / steps and a random start."""
    g = lambda Z, t: input_gradient(W, b, Z, t)  # noqa: E731
    rng = np.random.default_rng(seed)
    X_adv = pgd(X, y, g, eps, 2.5 * eps / steps, steps, rng)
    return accuracy(W, b, X_adv, y)
