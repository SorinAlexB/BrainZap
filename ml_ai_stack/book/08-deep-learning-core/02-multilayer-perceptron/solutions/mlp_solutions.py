"""Reference solutions for the chapter 8.2 exercises.

Exercise 1. 784*256 + 256 + 256*128 + 128 + 128*10 + 10 = 200,960 + 32,896 + 1,290
= 235,146 parameters.

Exercise 2. softmax(z + c)_k = e^c e^{z_k} / (e^c sum_j e^{z_j}) = softmax(z)_k.
For two classes, divide top and bottom by e^{z_1}:
e^{z_1} / (e^{z_1} + e^{z_2}) = 1 / (1 + e^{-(z_1 - z_2)}) = sigma(z_1 - z_2).
So a 2-class softmax has one redundant logit, which is why binary classifiers use
one sigmoid output.

Exercise 3. Four hidden half-plane units (x1 >= 0, x1 <= 1, x2 >= 0, x2 <= 1)
and an output unit computing their AND: step(h1 + h2 + h3 + h4 - 3.5).
Any convex polygon with k sides works the same way with k hidden units.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from mlp_numpy import sigmoid


def torch_parameter_count(sizes: list[int]) -> int:
    """Parameter count of a PyTorch MLP with these layer sizes."""
    layers: list[nn.Module] = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(m, n))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return sum(p.numel() for p in nn.Sequential(*layers).parameters())


def two_class_softmax(z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    """P(class 1) of a two-logit softmax, via the sigmoid."""
    return sigmoid(np.asarray(z1, dtype=float) - np.asarray(z2, dtype=float))


def square_network():
    """Step units: AND of the four half-planes that bound the unit square."""
    W1 = np.array([[1.0, -1.0, 0.0, 0.0],
                   [0.0, 0.0, 1.0, -1.0]])
    b1 = np.array([0.0, 1.0, 0.0, 1.0])        # x1>=0, 1-x1>=0, x2>=0, 1-x2>=0
    W2 = np.ones((4, 1))
    b2 = np.array([-3.5])
    return [W1, W2], [b1, b2]


def abs_network():
    """|x| = relu(x) + relu(-x)."""
    return [np.array([[1.0, -1.0]]), np.array([[1.0], [1.0]])], [np.zeros(2), np.zeros(1)]


def hat_network():
    """hat(x) = relu(x + 1) - 2 relu(x) + relu(x - 1)."""
    W1 = np.ones((1, 3))
    b1 = np.array([1.0, 0.0, -1.0])
    W2 = np.array([[1.0], [-2.0], [1.0]])
    return [W1, W2], [b1, np.zeros(1)]


_ACT = {"relu": nn.ReLU, "tanh": nn.Tanh, "logistic": nn.Sigmoid, "identity": nn.Identity}


class _SkPort(nn.Module):
    def __init__(self, body: nn.Sequential, binary: bool):
        super().__init__()
        self.body = body
        self.binary = binary

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.body(x)
        if self.binary:
            p = torch.sigmoid(z)
            return torch.cat([1 - p, p], dim=1)
        return torch.softmax(z, dim=1)


def torch_from_sklearn(clf) -> nn.Module:
    """A float64 PyTorch module returning clf.predict_proba-equivalent probabilities."""
    layers: list[nn.Module] = []
    n = len(clf.coefs_)
    for i, (W, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        lin = nn.Linear(W.shape[0], W.shape[1]).double()
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(W.T.copy()))
            lin.bias.copy_(torch.from_numpy(b.copy()))
        layers.append(lin)
        if i < n - 1:
            layers.append(_ACT[clf.activation]())
    return _SkPort(nn.Sequential(*layers), binary=clf.coefs_[-1].shape[1] == 1)
