"""Reference solutions for the chapter 2.11 exercises.

Exercise 1. J = [[2xy, x^2], [5, cos y]].

Exercise 2. Chain rule: df/dt = y x'(t) + x y'(t) = t^2 e^t + 2t e^t.
  Substituting first: f = t^2 e^t, product rule gives the same (t^2 + 2t) e^t.

Exercise 3. grad f = (3x^2 - 3, 2y - 2) = 0 gives x = +-1, y = 1.
  H = [[6x, 0], [0, 2]]. At (1, 1): eigenvalues 6, 2 -> minimum.
  At (-1, 1): eigenvalues -6, 2 -> saddle.

Exercise 4. Write p_i = e^{z_i} / S with S = sum_k e^{z_k}, so dS/dz_j = e^{z_j}.
  Quotient rule: dp_i/dz_j = (delta_ij e^{z_i} S - e^{z_i} e^{z_j}) / S^2 = p_i (delta_ij - p_j).
  Column j sums to p_j - p_j sum_i p_i = p_j - p_j = 0: the outputs always sum to 1,
  so no change of z can change their total.

Exercise 5. For the mean over n examples, dL/dy_hat_k = 2 (y_hat_k - y_k) / n.
  Then dZ = (dL/dy_hat outer w2) * (1 - A^2) with shape (n, p), and
  dW1 = dZ^T X (sum of per-example outer products), db1 = dZ summed over k,
  dw2 = A^T dL/dy_hat, db2 = sum of dL/dy_hat.

Exercise 6. Left to right keeps a 1 x 1000 row: 1*1000*1000 + 1*1000*1000 = 2e6.
  Right to left first forms a 1000 x 1000 product: 1000^3 + 1*1000*1000 = 1.001e9,
  about 500 times more. Reverse mode (left to right for a scalar output) wins.
"""
from __future__ import annotations

import math

import numpy as np


def exercise1_jacobian(v) -> np.ndarray:
    x, y = v
    return np.array([[2 * x * y, x**2], [5.0, math.cos(y)]])


def exercise1_f(v) -> np.ndarray:
    x, y = v
    return np.array([x**2 * y, 5 * x + math.sin(y)])


def exercise2_dfdt(t: float) -> float:
    x, y = math.exp(t), t**2
    dx, dy = math.exp(t), 2 * t
    return y * dx + x * dy


def exercise3_f(v) -> float:
    x, y = v
    return x**3 - 3 * x + y**2 - 2 * y


def exercise3_stationary_points():
    out = []
    for x in (1.0, -1.0):
        H = np.array([[6 * x, 0.0], [0.0, 2.0]])
        eig = np.linalg.eigvalsh(H)
        kind = "minimum" if eig.min() > 0 else ("maximum" if eig.max() < 0 else "saddle")
        out.append(((x, 1.0), kind))
    return out


def softmax(z) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


def softmax_jacobian(z) -> np.ndarray:
    p = softmax(z)
    return np.diag(p) - np.outer(p, p)


def mlp_batch_loss_and_grads(params: dict, X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = X.shape[0]
    Z = X @ params["W1"].T + params["b1"]          # (n, p)
    A = np.tanh(Z)
    y_hat = A @ params["w2"] + params["b2"]         # (n,)
    loss = float(np.mean((y_hat - y) ** 2))
    d_yhat = 2.0 * (y_hat - y) / n                  # (n,)
    d_w2 = A.T @ d_yhat
    d_b2 = float(d_yhat.sum())
    d_Z = np.outer(d_yhat, params["w2"]) * (1.0 - A**2)
    d_W1 = d_Z.T @ X
    d_b1 = d_Z.sum(axis=0)
    return loss, {"W1": d_W1, "b1": d_b1, "w2": d_w2, "b2": d_b2}


def chain_cost(shapes, order: str) -> int:
    """Multiplications to evaluate the product of matrices with the given shapes."""
    for (_, c), (r, _) in zip(shapes, shapes[1:]):
        if c != r:
            raise ValueError("shapes do not chain")
    if order == "left":
        rows, cols = shapes[0]
        cost = 0
        for r, c in shapes[1:]:
            cost += rows * cols * c
            cols = c
        return cost
    if order == "right":
        cols = shapes[-1][1]
        cost = 0
        for r, c in reversed(shapes[:-1]):
            cost += r * c * cols
        return cost
    raise ValueError("order must be 'left' or 'right'")
