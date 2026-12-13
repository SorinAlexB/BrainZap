"""Double descent with minimum-norm least squares on random Fourier features (chapter 6.3, Step 6)."""
from __future__ import annotations

import numpy as np


def smooth_target(x: np.ndarray) -> np.ndarray:
    """A smooth function on [0, 1] used for the demo."""
    return np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)


def fourier_feature_stream(x: np.ndarray, d_max: int, rng: np.random.Generator, scale: float = 25.0) -> np.ndarray:
    """Columns cos(w_j x + b_j), j < d_max, with w_j ~ N(0, scale^2) and b_j ~ U(0, 2 pi).

    The first d columns form the d-feature model, so the models are nested as d grows.
    """
    w = rng.normal(0, scale, size=d_max)
    b = rng.uniform(0, 2 * np.pi, size=d_max)
    return np.cos(np.outer(x, w) + b)


def min_norm_fit(Phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares weights of smallest norm, pinv(Phi) @ y; the ordinary least-squares solution when d <= n."""
    return np.linalg.pinv(Phi) @ y


def double_descent_curve(n: int = 20, noise: float = 0.3, d_max: int = 200, n_sims: int = 101,
                         scale: float = 25.0, seed: int = 0, ridge_lams=(0.01, 0.1, 1.0)) -> dict:
    """Median (over training sets) test MSE, train MSE and weight norm of the min-norm fit for d = 1 .. d_max.

    `ridge` maps each lambda to the median test MSE of ridge regression on all d_max features.

    Training inputs sit on a fixed grid (so that near-duplicate inputs do not dominate); only the noise and
    the random features change between simulations. Features are scaled by sqrt(2 / d) so that their
    kernel does not grow with d.
    """
    rng = np.random.default_rng(seed)
    x = (np.arange(n) + 0.5) / n
    x_test = np.linspace(0, 1, 400)
    f_test = smooth_target(x_test)
    ds = np.arange(1, d_max + 1)
    test, train, norm = (np.zeros((n_sims, d_max)) for _ in range(3))
    ridge = np.zeros((n_sims, len(ridge_lams)))
    for s in range(n_sims):
        y = smooth_target(x) + rng.normal(0, noise, n)
        F = fourier_feature_stream(np.r_[x, x_test], d_max, rng, scale)
        for i, d in enumerate(ds):
            G = F[:, :d] * np.sqrt(2.0 / d)
            w = min_norm_fit(G[:n], y)
            train[s, i] = np.mean((G[:n] @ w - y) ** 2)
            test[s, i] = np.mean((G[n:] @ w - f_test) ** 2)
            norm[s, i] = np.linalg.norm(w)
        for j, lam in enumerate(ridge_lams):                      # ridge at d_max, for comparison
            Gn = G[:n]
            w = Gn.T @ np.linalg.solve(Gn @ Gn.T + lam * np.eye(n), y)
            ridge[s, j] = np.mean((G[n:] @ w - f_test) ** 2)
    return dict(d=ds, test=np.median(test, 0), train=np.median(train, 0), norm=np.median(norm, 0),
                ridge=dict(zip(ridge_lams, np.median(ridge, 0))))
