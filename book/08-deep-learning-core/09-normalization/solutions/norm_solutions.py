"""Solutions to the exercises of chapter 8.9 (normalization)."""
from __future__ import annotations

import numpy as np

from normalization_scratch import batchnorm_forward, batchnorm_backward


def weight_scale_invariance(c: float, seed: int = 0) -> tuple[float, float]:
    """Scale the weights of a linear layer followed by batch norm by c > 0.

    Returns (max |output difference|, ratio of the gradient norms dW(cW) / dW(W)).
    The output does not change, and the weight gradient shrinks by exactly 1/c.
    Written answer: BN(h (cW)) = BN(c (h W)) because the mean scales by c and the
    standard deviation by c (with eps = 0 this is exact; eps = 1e-5 is negligible
    here), so the output is a function of the direction of each column of W only.
    A function f with f(cW) = f(W) has gradient with grad f(cW) = grad f(W) / c.
    """
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(32, 6))
    W = rng.normal(size=(6, 4))
    gamma, beta = rng.normal(1, 0.2, 4), rng.normal(size=4)
    weights = rng.normal(size=(32, 4))

    def out_and_dW(W_):
        out, cache = batchnorm_forward(h @ W_, gamma, beta, eps=0.0)
        dz, _, _ = batchnorm_backward(2 * weights * out, cache)
        return out, h.T @ dz

    out1, g1 = out_and_dW(W)
    out2, g2 = out_and_dW(c * W)
    return float(np.abs(out1 - out2).max()), float(np.linalg.norm(g2) / np.linalg.norm(g1))


def fold_batchnorm(W: np.ndarray, b: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
                   running_mean: np.ndarray, running_var: np.ndarray, eps: float = 1e-5):
    """Fold an evaluation-mode batch norm into the linear layer (x -> x @ W + b) before it.

    Returns (W2, b2) with  x @ W2 + b2 == BN_eval(x @ W + b).
    Evaluation-mode batch norm is a fixed per-feature affine map, so the two
    affine maps compose into one.
    """
    scale = gamma / np.sqrt(running_var + eps)
    return W * scale, (b - running_mean) * scale + beta


def groupnorm_forward(x: np.ndarray, groups: int, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5):
    """Group norm for x of shape (N, C, H, W): normalize each example over groups of C/groups channels."""
    n, c, h, w = x.shape
    if c % groups:
        raise ValueError("channels must be divisible by groups")
    xg = x.reshape(n, groups, -1)
    mean = xg.mean(axis=2, keepdims=True)
    var = xg.var(axis=2, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xhat = ((xg - mean) * inv_std).reshape(n, c, h, w)
    out = gamma.reshape(1, c, 1, 1) * xhat + beta.reshape(1, c, 1, 1)
    return out, (xhat, inv_std, gamma, groups)


def groupnorm_backward(dout: np.ndarray, cache):
    """Gradients of group norm. Returns (dx, dgamma, dbeta)."""
    xhat, inv_std, gamma, groups = cache
    n, c, h, w = xhat.shape
    dgamma = (dout * xhat).sum(axis=(0, 2, 3))
    dbeta = dout.sum(axis=(0, 2, 3))
    dxhat = (dout * gamma.reshape(1, c, 1, 1)).reshape(n, groups, -1)
    xh = xhat.reshape(n, groups, -1)
    m = xh.shape[2]
    dx = inv_std / m * (m * dxhat - dxhat.sum(axis=2, keepdims=True)
                        - xh * (dxhat * xh).sum(axis=2, keepdims=True))
    return dx.reshape(n, c, h, w), dgamma, dbeta
