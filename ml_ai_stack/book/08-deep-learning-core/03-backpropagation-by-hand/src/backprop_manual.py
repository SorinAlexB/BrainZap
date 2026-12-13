"""Backpropagation written out by hand, in NumPy (chapter 8.3).

Two parts:
- the tiny 2-2-1 network of the worked example, every intermediate named;
- a vectorised 2-layer network with softmax cross-entropy for real batches.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

Array = np.ndarray


def sigmoid(z: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


# ---------------------------------------------------------------------------
# The worked example: x (2) -> sigmoid hidden (2) -> sigmoid output (1), BCE loss
# ---------------------------------------------------------------------------

def tiny_params() -> dict[str, Array]:
    """The input, label and starting weights of the worked example.

    W1[i, j] is the weight from input i to hidden unit j.
    """
    return {
        "x": np.array([0.5, -1.0]),
        "y": np.array(1.0),
        "W1": np.array([[0.4, -0.2],
                        [0.3, 0.6]]),
        "b1": np.array([0.1, -0.1]),
        "w2": np.array([0.7, -0.5]),
        "b2": np.array(0.2),
    }


def tiny_forward(p: dict[str, Array]) -> dict[str, Array]:
    """Forward pass; returns every intermediate value."""
    z1 = p["x"] @ p["W1"] + p["b1"]
    h = sigmoid(z1)
    z2 = h @ p["w2"] + p["b2"]
    y_hat = sigmoid(z2)
    y = p["y"]
    loss = -(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))
    return {"z1": z1, "h": h, "z2": z2, "y_hat": y_hat, "loss": loss}


def tiny_backward(p: dict[str, Array], c: dict[str, Array]) -> dict[str, Array]:
    """Backward pass by the chain rule; returns dL/d(every intermediate and parameter)."""
    dz2 = c["y_hat"] - p["y"]                 # sigmoid + BCE collapse to this
    dw2 = dz2 * c["h"]
    db2 = dz2
    dh = dz2 * p["w2"]
    dz1 = dh * c["h"] * (1 - c["h"])          # sigmoid'(z) = s (1 - s)
    dW1 = np.outer(p["x"], dz1)
    db1 = dz1
    dx = p["W1"] @ dz1
    return {"dz2": dz2, "dw2": dw2, "db2": db2, "dh": dh, "dz1": dz1,
            "dW1": dW1, "db1": db1, "dx": dx}


def tiny_loss(p: dict[str, Array]) -> float:
    return float(tiny_forward(p)["loss"])


# ---------------------------------------------------------------------------
# A vectorised two-layer network with softmax cross-entropy
# ---------------------------------------------------------------------------

def _act(name: str) -> tuple[Callable[[Array], Array], Callable[[Array, Array], Array]]:
    """(phi, phi') where phi' takes (z, phi(z)) to reuse the forward value."""
    if name == "sigmoid":
        return sigmoid, lambda z, h: h * (1 - h)
    if name == "tanh":
        return np.tanh, lambda z, h: 1 - h ** 2
    if name == "relu":
        return (lambda z: np.maximum(0.0, z)), (lambda z, h: (z > 0).astype(float))
    raise ValueError(f"unknown activation {name!r}")


def init_two_layer(n_in: int, n_hidden: int, n_out: int, seed: int = 0) -> dict[str, Array]:
    """Weights N(0, 1/fan_in), zero biases."""
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, 1 / np.sqrt(n_in), size=(n_in, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, 1 / np.sqrt(n_hidden), size=(n_hidden, n_out)),
        "b2": np.zeros(n_out),
    }


def forward(params: dict[str, Array], X: Array, y: Array, activation: str = "relu"):
    """Mean softmax cross-entropy of integer labels y; returns (loss, cache)."""
    phi, _ = _act(activation)
    Z1 = X @ params["W1"] + params["b1"]
    H = phi(Z1)
    Z2 = H @ params["W2"] + params["b2"]
    Z2s = Z2 - Z2.max(axis=1, keepdims=True)
    logP = Z2s - np.log(np.exp(Z2s).sum(axis=1, keepdims=True))   # log-softmax
    N = X.shape[0]
    loss = -logP[np.arange(N), y].mean()
    return float(loss), {"X": X, "y": y, "Z1": Z1, "H": H, "P": np.exp(logP)}


def backward(params: dict[str, Array], cache: dict, activation: str = "relu") -> dict[str, Array]:
    """Gradients of the mean cross-entropy with respect to every parameter."""
    _, dphi = _act(activation)
    X, y, Z1, H, P = cache["X"], cache["y"], cache["Z1"], cache["H"], cache["P"]
    N = X.shape[0]
    dZ2 = P.copy()
    dZ2[np.arange(N), y] -= 1.0
    dZ2 /= N                                   # (P - Y) / N
    grads = {"W2": H.T @ dZ2, "b2": dZ2.sum(axis=0)}
    dH = dZ2 @ params["W2"].T
    dZ1 = dH * dphi(Z1, H)
    grads["W1"] = X.T @ dZ1
    grads["b1"] = dZ1.sum(axis=0)
    return grads


def numerical_gradient(f: Callable[[], float], arr: Array, eps: float = 1e-6) -> Array:
    """Central differences of f() with respect to every entry of arr (modified in place, then restored)."""
    g = np.zeros_like(arr, dtype=float)
    it = np.nditer(arr, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = arr[i]
        arr[i] = old + eps
        f_plus = f()
        arr[i] = old - eps
        f_minus = f()
        arr[i] = old
        g[i] = (f_plus - f_minus) / (2 * eps)
    return g


def relative_error(a: Array, b: Array) -> float:
    """max|a - b| / (max|a| + max|b|), a scale-free gradient-check score."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = max(np.abs(a).max() + np.abs(b).max(), 1e-12)
    return float(np.abs(a - b).max() / denom)


def train_two_layer(X: Array, y: Array, n_hidden: int = 32, lr: float = 0.5, epochs: int = 30,
                    batch_size: int = 64, activation: str = "relu", seed: int = 0):
    """Minibatch SGD with hand-written backprop. Returns (params, loss per epoch).

    A final batch smaller than batch_size is dropped each epoch: a tiny batch
    gives a very noisy gradient step at full learning rate.
    """
    rng = np.random.default_rng(seed)
    params = init_two_layer(X.shape[1], n_hidden, int(y.max()) + 1, seed=seed)
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for start in range(0, len(X), batch_size):
            idx = order[start:start + batch_size]
            if len(idx) < batch_size:
                break
            _, cache = forward(params, X[idx], y[idx], activation)
            grads = backward(params, cache, activation)
            for k in params:
                params[k] -= lr * grads[k]
        history.append(forward(params, X, y, activation)[0])
    return params, history


def predict(params: dict[str, Array], X: Array, activation: str = "relu") -> Array:
    phi, _ = _act(activation)
    return (phi(X @ params["W1"] + params["b1"]) @ params["W2"] + params["b2"]).argmax(axis=1)
