"""Reference solutions for the chapter 8.3 exercises.

Exercise 1 (y = 0). dL/dz2 = y_hat - 0 = 0.5975. Every gradient is that
number times the same chain of local derivatives as before, so every gradient
is multiplied by 0.5975 / (-0.4025) and flips sign:
dw2 = (0.2987, 0.1852), db2 = 0.5975, dz1 = (0.1046, -0.0639),
dW1 = [[0.0523, -0.0320], [-0.1046, 0.0639]]. With y = 0 the loss wants y_hat
smaller, so every push is reversed.

Exercise 2. dL/dy_hat = y_hat - y and dy_hat/dz = y_hat (1 - y_hat), so
dL/dz = (y_hat - y) y_hat (1 - y_hat). At z = -10, y = 1: y_hat = 4.54e-5, so
squared error gives dL/dz = -4.5e-5 (almost no signal: the sigmoid is
saturated), while cross-entropy gives y_hat - y = -0.99995. Cross-entropy
learns fastest exactly when the model is confidently wrong.

Exercise 5. H2 = relu(Z) + H1 with Z = H1 W + b. H1 reaches the loss along two
paths, and the chain rule adds the two contributions:
dH1 = dH2 (identity path) + (dH2 * relu'(Z)) W^T. Because the identity path
passes dH2 through unchanged, a stack of residual blocks always has a gradient
path with no multiplication by weights or activation derivatives, which is why
very deep residual networks do not suffer vanishing gradients the way plain
deep stacks do (He et al. 2016).
"""
from __future__ import annotations

import numpy as np

from backprop_manual import _act, backward, forward, sigmoid, tiny_backward, tiny_forward, tiny_params


def tiny_grads_for_label(y: float) -> dict[str, np.ndarray]:
    p = tiny_params()
    p["y"] = np.array(float(y))
    return tiny_backward(p, tiny_forward(p))


def sigmoid_mse_dz(z: float, y: float) -> float:
    s = float(sigmoid(z))
    return (s - y) * s * (1 - s)


def sigmoid_bce_dz(z: float, y: float) -> float:
    return float(sigmoid(z)) - y


def loss_l2(params, X, y, lam, activation="relu") -> float:
    base, _ = forward(params, X, y, activation)
    return base + 0.5 * lam * (np.sum(params["W1"] ** 2) + np.sum(params["W2"] ** 2))


def backward_l2(params, cache, lam, activation="relu"):
    g = backward(params, cache, activation)
    g["W1"] = g["W1"] + lam * params["W1"]
    g["W2"] = g["W2"] + lam * params["W2"]
    return g


def forward3(params, X, y):
    """X -> relu -> relu -> softmax, mean cross-entropy. Returns (loss, cache)."""
    Z1 = X @ params["W1"] + params["b1"]
    H1 = np.maximum(0, Z1)
    Z2 = H1 @ params["W2"] + params["b2"]
    H2 = np.maximum(0, Z2)
    Z3 = H2 @ params["W3"] + params["b3"]
    Z3 = Z3 - Z3.max(axis=1, keepdims=True)
    logP = Z3 - np.log(np.exp(Z3).sum(axis=1, keepdims=True))
    loss = -logP[np.arange(len(y)), y].mean()
    return float(loss), {"X": X, "y": y, "Z1": Z1, "H1": H1, "Z2": Z2, "H2": H2, "P": np.exp(logP)}


def backward3(params, c):
    N = len(c["y"])
    dZ3 = c["P"].copy()
    dZ3[np.arange(N), c["y"]] -= 1
    dZ3 /= N
    g = {"W3": c["H2"].T @ dZ3, "b3": dZ3.sum(0)}
    dZ2 = (dZ3 @ params["W3"].T) * (c["Z2"] > 0)
    g["W2"], g["b2"] = c["H1"].T @ dZ2, dZ2.sum(0)
    dZ1 = (dZ2 @ params["W2"].T) * (c["Z1"] > 0)
    g["W1"], g["b1"] = c["X"].T @ dZ1, dZ1.sum(0)
    return g


def residual_block_backward(H1, W, b, dH2):
    """Gradients of H2 = relu(H1 W + b) + H1, given dL/dH2."""
    Z = H1 @ W + b
    dZ = dH2 * (Z > 0)
    dW = H1.T @ dZ
    db = dZ.sum(axis=0)
    dH1 = dH2 + dZ @ W.T          # identity path + layer path
    return dH1, dW, db


__all__ = ["tiny_grads_for_label", "sigmoid_mse_dz", "sigmoid_bce_dz", "loss_l2", "backward_l2",
           "forward3", "backward3", "residual_block_backward", "_act"]
