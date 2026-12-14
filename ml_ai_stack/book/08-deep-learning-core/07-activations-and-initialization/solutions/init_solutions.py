"""Reference solutions for the chapter 8.7 exercises.

Exercise 1. For U(-a, a), Var = a^2 / 3, so a = sqrt(3) * std. Glorot: std^2 =
2 / (n_in + n_out) gives a = sqrt(6 / (n_in + n_out)); variance 1 / (3 n_in)
gives a = 1 / sqrt(n_in). Leaky ReLU: phi(z)^2 = z^2 for z > 0 and a^2 z^2 for
z < 0. By symmetry each half carries E[z^2] / 2 = 1/2, so
E[phi(z)^2] = (1 + a^2) / 2.

Exercise 2. With constant first-layer weights every hidden unit computes the
same function of the input, so each receives the same gradient (the output
weights differ only if they started different; here they start equal too). The
update keeps them equal, by induction, forever: the layer acts like one unit.

Exercise 3. With variance 1 / (3n) and ReLU, the second moment is multiplied
by n * 1/(3n) * 1/2 = 1/6 per layer, the rms by 1/sqrt(6). The default
biases (U(+-1/sqrt(n))) add a constant of variance 1/(3n) to every
pre-activation, so the signal no longer goes to zero: it settles at a level set
by the biases, and that level carries almost no information about the input.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


def uniform_bound(std: float) -> float:
    return math.sqrt(3.0) * std


def leaky_relu_second_moment(a: float) -> float:
    return (1.0 + a * a) / 2.0


def hidden_unit_spread(init_value: float | None, steps: int = 500, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(64, 2))
    y = np.sin(2 * X[:, :1]) + X[:, 1:] ** 2
    if init_value is None:
        W1 = rng.normal(0.0, math.sqrt(0.5), size=(2, 8))
    else:
        W1 = np.full((2, 8), float(init_value))
    b1, W2, b2 = np.zeros(8), np.full((8, 1), 0.1), np.zeros(1)
    lr = 0.1
    for _ in range(steps):
        H = np.tanh(X @ W1 + b1)
        out = H @ W2 + b2
        d_out = 2 * (out - y) / len(X)
        dW2, db2 = H.T @ d_out, d_out.sum(0)
        dZ = (d_out @ W2.T) * (1 - H ** 2)
        dW1, db1 = X.T @ dZ, dZ.sum(0)
        W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2
    cols = W1.T                                   # one row per hidden unit
    return float(np.max(np.abs(cols[:, None, :] - cols[None, :, :])))


def default_shrink_per_layer(seed: int = 0, depth: int = 20, width: int = 256, bias: bool = False) -> float:
    torch.manual_seed(seed)
    layers = [nn.Linear(width, width, bias=bias) for _ in range(depth)]
    h = torch.randn(1024, width)
    ratios = []
    with torch.no_grad():
        for i, lin in enumerate(layers):
            new = lin(h)
            if i < depth - 1:
                new = torch.relu(new)
            ratios.append((new.pow(2).mean().sqrt() / h.pow(2).mean().sqrt()).item())
            h = new
    return float(np.exp(np.mean(np.log(ratios))))


def orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(n, n))
    Q, R = np.linalg.qr(A)
    return Q * np.sign(np.diag(R))


def norm_spread(init: str, depth: int = 100, seed: int = 0, width: int = 128) -> float:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(64, width))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    for _ in range(depth):
        if init == "orthogonal":
            W = orthogonal(width, rng)
        elif init == "gaussian":
            W = rng.normal(0.0, 1 / math.sqrt(width), size=(width, width))
        else:
            raise ValueError(init)
        X = X @ W
    norms = np.linalg.norm(X, axis=1)
    return float(norms.max() / norms.min())
