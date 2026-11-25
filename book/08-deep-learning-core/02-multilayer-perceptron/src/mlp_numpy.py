"""Forward pass of a multilayer perceptron in NumPy (chapter 8.2)."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

Array = np.ndarray


def step(z: Array) -> Array:
    """Heaviside step: 1.0 where z >= 0, else 0.0."""
    return (np.asarray(z) >= 0).astype(float)


def sigmoid(z: Array) -> Array:
    """Logistic function 1 / (1 + exp(-z)), computed without overflow."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def relu(z: Array) -> Array:
    """max(0, z), elementwise."""
    return np.maximum(0.0, z)


def identity(z: Array) -> Array:
    return np.asarray(z, dtype=float)


def softmax(z: Array) -> Array:
    """Row-wise softmax. Subtracting the row max leaves the result unchanged
    but keeps exp from overflowing."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


ACTIVATIONS: dict[str, Callable[[Array], Array]] = {
    "step": step, "sigmoid": sigmoid, "logistic": sigmoid, "tanh": np.tanh,
    "relu": relu, "identity": identity, "softmax": softmax,
}


def mlp_forward(X: Array, weights: Sequence[Array], biases: Sequence[Array],
                hidden: str = "relu", output: str = "identity") -> Array:
    """Run X (n_samples, n_in) through dense layers.

    weights[l] has shape (n_in_l, n_out_l), the scikit-learn convention, so a
    layer computes act(H @ W + b). `hidden` is applied after every layer but
    the last, `output` after the last.
    """
    if len(weights) != len(biases) or not weights:
        raise ValueError("need the same, non-zero number of weight matrices and bias vectors")
    H = np.asarray(X, dtype=float)
    for i, (W, b) in enumerate(zip(weights, biases)):
        Z = H @ W + b
        act = output if i == len(weights) - 1 else hidden
        H = ACTIVATIONS[act](Z)
    return H


def init_mlp(sizes: Sequence[int], seed: int = 0) -> tuple[list[Array], list[Array]]:
    """Random weights for layer sizes like [64, 32, 10]: N(0, 1/n_in), zero biases."""
    rng = np.random.default_rng(seed)
    Ws = [rng.normal(0.0, 1.0 / np.sqrt(m), size=(m, n)) for m, n in zip(sizes[:-1], sizes[1:])]
    bs = [np.zeros(n) for n in sizes[1:]]
    return Ws, bs


def count_parameters(sizes: Sequence[int]) -> int:
    """Weights plus biases of a dense network with these layer sizes."""
    return sum(m * n + n for m, n in zip(sizes[:-1], sizes[1:]))


def xor_network() -> tuple[list[Array], list[Array]]:
    """Hand-set step-unit weights: hidden = (OR, NAND), output = AND of them."""
    W1 = np.array([[1.0, -1.0], [1.0, -1.0]])   # column 0: OR, column 1: NAND
    b1 = np.array([-0.5, 1.5])
    W2 = np.array([[1.0], [1.0]])               # AND of the two hidden units
    b2 = np.array([-1.5])
    return [W1, W2], [b1, b2]


def relu_interpolant(f: Callable[[Array], Array], knots: Array) -> tuple[list[Array], list[Array]]:
    """A one-hidden-layer ReLU network equal to the piecewise-linear
    interpolant of f at the sorted knots (on [knots[0], knots[-1]]).

    Hidden unit i computes relu(x - knots[i]); the output weights are the
    changes of slope at each knot, and the output bias is f(knots[0]).
    """
    t = np.asarray(knots, dtype=float)
    y = np.asarray(f(t), dtype=float)
    slopes = np.diff(y) / np.diff(t)
    out_w = np.concatenate([[slopes[0]], np.diff(slopes)])   # one per knot except the last
    W1 = np.ones((1, len(t) - 1))
    b1 = -t[:-1]
    W2 = out_w.reshape(-1, 1)
    b2 = np.array([y[0]])
    return [W1, W2], [b1, b2]
