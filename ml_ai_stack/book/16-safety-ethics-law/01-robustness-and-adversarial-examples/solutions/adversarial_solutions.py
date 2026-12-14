"""Reference solutions for the chapter 16.1 exercises.

Exercise 1 (written). Linearised loss L(x) + delta . g. Over the l-inf ball
|delta_i| <= eps the sum delta . g = sum_i delta_i g_i is maximised term by term
by delta_i = eps * sign(g_i), giving eps * sum_i |g_i| = eps * |g|_1. Over the l2
ball |delta|_2 <= eps, Cauchy-Schwarz gives delta . g <= |delta|_2 |g|_2 <= eps |g|_2,
with equality at delta = eps * g / |g|_2. So the l2 step points along the gradient
itself, not its sign, and gains eps * |g|_2. Since |g|_1 >= |g|_2 (and |g|_1 can be up
to sqrt(d) times larger), the same eps buys much more loss in l-inf than in l2.
"""
from __future__ import annotations

import numpy as np

from adversarial import accuracy, input_gradient, one_hot, predict, robust_accuracy, softmax


def project_l2(X_adv: np.ndarray, X: np.ndarray, eps: float, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Pull each row of X_adv back into the l2 ball of radius eps around the matching row of X, then clip to the box."""
    delta = X_adv - X
    norms = np.linalg.norm(delta, axis=1, keepdims=True)
    scale = np.minimum(1.0, eps / np.maximum(norms, 1e-12))
    return np.clip(X + delta * scale, lo, hi)


def pgd_l2(W: np.ndarray, b: np.ndarray, X: np.ndarray, y: np.ndarray, eps: float,
           steps: int = 20, alpha: float | None = None) -> np.ndarray:
    """Exercise 2: l2 PGD on softmax regression; each step moves alpha along g / |g|_2."""
    alpha = 2.5 * eps / steps if alpha is None else alpha
    X_adv = X.copy()
    for _ in range(steps):
        g = input_gradient(W, b, X_adv, y)
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        X_adv = project_l2(X_adv + alpha * g, X, eps)
    return X_adv


def targeted_pgd(W: np.ndarray, b: np.ndarray, X: np.ndarray, target: np.ndarray, eps: float,
                 steps: int = 40, alpha: float | None = None) -> np.ndarray:
    """Exercise 3: make the model predict `target` by descending the loss of the target label."""
    alpha = 2.5 * eps / steps if alpha is None else alpha
    X_adv = X.copy()
    for _ in range(steps):
        g = input_gradient(W, b, X_adv, target)
        X_adv = np.clip(np.clip(X_adv - alpha * np.sign(g), X - eps, X + eps), 0.0, 1.0)
    return X_adv


def noise_vs_adversarial(w: np.ndarray, eps: float, trials: int = 20000, seed: int = 0) -> tuple[float, float, float]:
    """Exercise 4: change in w . x from the adversarial step versus random +-eps noise.

    Returns (adversarial change, measured std of the random change, predicted std eps * |w|_2).
    """
    rng = np.random.default_rng(seed)
    adv = eps * np.abs(w).sum()
    noise = eps * rng.choice([-1.0, 1.0], size=(trials, len(w)))
    return float(adv), float((noise @ w).std()), float(eps * np.linalg.norm(w))


def robust_curve(W: np.ndarray, b: np.ndarray, X: np.ndarray, y: np.ndarray, eps_list) -> list[float]:
    """Exercise 5a: PGD robust accuracy at each radius."""
    return [robust_accuracy(W, b, X, y, e) for e in eps_list]


def min_eps_bisection(W: np.ndarray, b: np.ndarray, x: np.ndarray, c: int,
                      hi: float = 1.0, iters: int = 20) -> float:
    """Exercise 5b: smallest l-inf radius at which 40-step PGD flips the prediction of one input, by bisection."""
    X1, y1 = x[None, :], np.array([c])
    grad = lambda Z, t: input_gradient(W, b, Z, t)  # noqa: E731
    lo_e, hi_e = 0.0, hi
    for _ in range(iters):
        mid = (lo_e + hi_e) / 2
        X_adv = X1.copy()
        for _ in range(40):
            X_adv = np.clip(np.clip(X_adv + (2.5 * mid / 40) * np.sign(grad(X_adv, y1)), X1 - mid, X1 + mid), 0, 1)
        if predict(W, b, X_adv)[0] != c:
            hi_e = mid
        else:
            lo_e = mid
    return hi_e


def linear_flip_bound(W: np.ndarray, b: np.ndarray, x: np.ndarray, c: int) -> float:
    """Exact radius to flip a linear model when no pixel clip binds: min over r of margin / |w_c - w_r|_1."""
    z = x @ W + b
    return float(min((z[c] - z[r]) / np.abs(W[:, c] - W[:, r]).sum() for r in range(W.shape[1]) if r != c))


def scan_corner_patches(predict_fn, X: np.ndarray, size: int = 2) -> dict[str, float]:
    """Exercise 6: for each corner of 8 x 8 images, stamp a white size x size patch and return the largest share
    of images (among those whose class changes) that the patch sends to one single class.

    A backdoor trigger shows up as a corner whose patch sends most images to the same target class; an
    honest model's predictions change by a small and scattered amount.
    """
    base = predict_fn(X)
    corners = {"top-left": (0, 0), "top-right": (0, 8 - size), "bottom-left": (8 - size, 0), "bottom-right": (8 - size, 8 - size)}
    out = {}
    for name, (r, c) in corners.items():
        Z = X.copy().reshape(-1, 8, 8)
        Z[:, r:r + size, c:c + size] = 1.0
        new = predict_fn(Z.reshape(-1, 64))
        counts = np.bincount(new[new != base], minlength=10)
        out[name] = float(counts.max() / len(X))
    return out


__all__ = ["scan_corner_patches", "project_l2", "pgd_l2", "targeted_pgd", "noise_vs_adversarial", "robust_curve",
           "min_eps_bisection", "linear_flip_bound", "accuracy", "softmax", "one_hot"]
