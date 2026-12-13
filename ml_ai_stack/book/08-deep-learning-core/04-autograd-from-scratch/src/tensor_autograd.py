"""A small-tensor reverse-mode autograd engine on top of NumPy (chapter 8.4).

The same idea as scalar_autograd.Value, but each node holds an array, so one
node can stand for a whole matrix product instead of millions of scalar nodes.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum grad down to `shape`, undoing NumPy broadcasting.

    If x of shape (3,) was broadcast to (4, 3) in the forward pass, each x[j]
    was used 4 times, so its gradient is the sum over the broadcast axis.
    """
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    """An array that records the operations applied to it."""

    def __init__(self, data, parents: tuple["Tensor", ...] = (), op: str = ""):
        self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self._parents = parents
        self._backward: Callable[[], None] = lambda: None
        self.op = op

    shape = property(lambda self: self.data.shape)

    def __repr__(self) -> str:
        return f"Tensor(shape={self.data.shape}, op={self.op!r})"

    @staticmethod
    def _lift(x) -> "Tensor":
        return x if isinstance(x, Tensor) else Tensor(x)

    # --- elementwise binary ops (with broadcasting) -------------------------
    def __add__(self, other) -> "Tensor":
        other = self._lift(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += _unbroadcast(out.grad, self.shape)
            other.grad += _unbroadcast(out.grad, other.shape)
        out._backward = _backward
        return out

    def __mul__(self, other) -> "Tensor":
        other = self._lift(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += _unbroadcast(other.data * out.grad, self.shape)
            other.grad += _unbroadcast(self.data * out.grad, other.shape)
        out._backward = _backward
        return out

    def __pow__(self, k: float) -> "Tensor":
        out = Tensor(self.data ** k, (self,), f"**{k}")

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-self._lift(other))

    def __truediv__(self, other):
        return self * self._lift(other) ** -1.0

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other):
        return self._lift(other) - self

    def __rtruediv__(self, other):
        return self._lift(other) / self

    # --- matrix product -----------------------------------------------------
    def __matmul__(self, other) -> "Tensor":
        other = self._lift(other)
        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError("matmul supports 2-D tensors only")
        out = Tensor(self.data @ other.data, (self, other), "@")

        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad
        out._backward = _backward
        return out

    # --- reductions and reshaping -------------------------------------------
    def sum(self, axis: int | None = None, keepdims: bool = False) -> "Tensor":
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.shape)
        out._backward = _backward
        return out

    def mean(self, axis: int | None = None, keepdims: bool = False) -> "Tensor":
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    @property
    def T(self) -> "Tensor":
        out = Tensor(self.data.T, (self,), "T")

        def _backward():
            self.grad += out.grad.T
        out._backward = _backward
        return out

    def reshape(self, *shape: int) -> "Tensor":
        out = Tensor(self.data.reshape(*shape), (self,), "reshape")

        def _backward():
            self.grad += out.grad.reshape(self.shape)
        out._backward = _backward
        return out

    # --- elementwise functions ----------------------------------------------
    def _unary(self, value: np.ndarray, local_grad: np.ndarray, op: str) -> "Tensor":
        out = Tensor(value, (self,), op)

        def _backward():
            self.grad += local_grad * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = np.exp(self.data)
        return self._unary(e, e, "exp")

    def log(self):
        return self._unary(np.log(self.data), 1.0 / self.data, "log")

    def tanh(self):
        t = np.tanh(self.data)
        return self._unary(t, 1.0 - t ** 2, "tanh")

    def sigmoid(self):
        s = 0.5 * (1.0 + np.tanh(0.5 * self.data))          # overflow-free sigmoid
        return self._unary(s, s * (1.0 - s), "sigmoid")

    def relu(self):
        return self._unary(np.maximum(self.data, 0.0), (self.data > 0).astype(float), "relu")

    def logsumexp(self, axis: int = -1) -> "Tensor":
        """log(sum(exp(x), axis, keepdims=True)), computed stably; its gradient is softmax."""
        m = self.data.max(axis=axis, keepdims=True)
        lse = m + np.log(np.exp(self.data - m).sum(axis=axis, keepdims=True))
        out = Tensor(lse, (self,), "logsumexp")

        def _backward():
            self.grad += np.exp(self.data - lse) * out.grad
        out._backward = _backward
        return out

    # --- backward -----------------------------------------------------------
    def backward(self) -> None:
        """Backpropagate from this (scalar) tensor to every tensor it depends on."""
        if self.data.size != 1:
            raise ValueError("backward() needs a scalar output; reduce with .sum() or .mean() first")
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                order.append(node)
            elif id(node) not in seen:
                seen.add(id(node))
                stack.append((node, True))
                stack.extend((p, False) for p in node._parents if id(p) not in seen)
        for node in order:
            node.grad = np.zeros_like(node.data)
        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            node._backward()


def cross_entropy(logits: Tensor, y: np.ndarray) -> Tensor:
    """Mean softmax cross-entropy of integer labels y, built from primitives."""
    log_probs = logits - logits.logsumexp(axis=1)
    onehot = np.zeros(logits.shape)
    onehot[np.arange(len(y)), y] = 1.0
    return -(log_probs * onehot).sum() * (1.0 / len(y))
