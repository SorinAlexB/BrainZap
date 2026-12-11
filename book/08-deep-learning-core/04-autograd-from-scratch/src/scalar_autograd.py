"""A scalar reverse-mode automatic differentiation engine (chapter 8.4).

Inspired by Andrej Karpathy's micrograd (https://github.com/karpathy/micrograd);
written independently for this book.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable


class Value:
    """A scalar that remembers how it was computed, so it can backpropagate.

    Each Value stores its number (`data`), the gradient of the final output with
    respect to it (`grad`, filled by `backward`), its parent Values, and a
    closure `_backward` that adds this node's contribution to its parents' grads.
    """

    __slots__ = ("data", "grad", "_parents", "_backward", "op")

    def __init__(self, data: float, parents: tuple["Value", ...] = (), op: str = ""):
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._backward: Callable[[], None] = lambda: None
        self.op = op

    def __repr__(self) -> str:
        return f"Value(data={self.data:.4g}, grad={self.grad:.4g})"

    # --- binary operations -------------------------------------------------
    def __add__(self, other: "Value | float") -> "Value":
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other: "Value | float") -> "Value":
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k: float) -> "Value":
        if isinstance(k, Value):
            raise TypeError("only constant exponents are supported; use exp(k * log(x))")
        out = Value(self.data ** k, (self,), f"**{k}")

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def __neg__(self) -> "Value":
        return self * -1.0

    def __sub__(self, other: "Value | float") -> "Value":
        return self + (-other)

    def __truediv__(self, other: "Value | float") -> "Value":
        other = other if isinstance(other, Value) else Value(other)
        return self * other ** -1.0

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other: float) -> "Value":
        return Value(other) - self

    def __rtruediv__(self, other: float) -> "Value":
        return Value(other) / self

    # --- unary functions ----------------------------------------------------
    def exp(self) -> "Value":
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad          # d/dx e^x = e^x
        out._backward = _backward
        return out

    def log(self) -> "Value":
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += out.grad / self.data
        out._backward = _backward
        return out

    def tanh(self) -> "Value":
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1.0 - t * t) * out.grad
        out._backward = _backward
        return out

    def sigmoid(self) -> "Value":
        x = self.data
        s = 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))
        out = Value(s, (self,), "sigmoid")

        def _backward():
            self.grad += s * (1.0 - s) * out.grad
        out._backward = _backward
        return out

    def relu(self) -> "Value":
        out = Value(self.data if self.data > 0 else 0.0, (self,), "relu")

        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out

    # --- the backward pass --------------------------------------------------
    def backward(self) -> None:
        """Fill .grad of every Value this one depends on with d(self)/d(that)."""
        order = topological_order(self)
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            node._backward()


def topological_order(root: Value) -> list[Value]:
    """Every node reachable from root, each after all of its parents.

    Iterative depth-first search, so deep graphs do not hit Python's recursion limit.
    """
    order: list[Value] = []
    visited: set[int] = set()
    stack: list[tuple[Value, bool]] = [(root, False)]
    while stack:
        node, parents_done = stack.pop()
        if parents_done:
            order.append(node)
            continue
        if id(node) in visited:
            continue
        visited.add(id(node))
        stack.append((node, True))
        for p in node._parents:
            if id(p) not in visited:
                stack.append((p, False))
    return order


class Dual:
    """A dual number a + b*eps with eps^2 = 0, for forward-mode differentiation.

    `val` is the value, `dot` the derivative with respect to the one input
    whose dot was seeded with 1.
    """

    __slots__ = ("val", "dot")

    def __init__(self, val: float, dot: float = 0.0):
        self.val, self.dot = float(val), float(dot)

    def _lift(self, o):
        return o if isinstance(o, Dual) else Dual(o)

    def __add__(self, o):
        o = self._lift(o)
        return Dual(self.val + o.val, self.dot + o.dot)

    def __mul__(self, o):
        o = self._lift(o)
        return Dual(self.val * o.val, self.dot * o.val + self.val * o.dot)

    __radd__, __rmul__ = __add__, __mul__

    def __sub__(self, o):
        o = self._lift(o)
        return Dual(self.val - o.val, self.dot - o.dot)

    def __rsub__(self, o):
        return self._lift(o) - self

    def __truediv__(self, o):
        o = self._lift(o)
        return Dual(self.val / o.val, (self.dot * o.val - self.val * o.dot) / o.val ** 2)

    def exp(self):
        e = math.exp(self.val)
        return Dual(e, e * self.dot)

    def log(self):
        return Dual(math.log(self.val), self.dot / self.val)

    def tanh(self):
        t = math.tanh(self.val)
        return Dual(t, (1 - t * t) * self.dot)


def forward_mode_gradient(f: Callable[..., Dual], xs: Iterable[float]) -> list[float]:
    """Gradient of f at xs by forward mode: one pass per input."""
    xs = list(xs)
    grad = []
    for i in range(len(xs)):
        args = [Dual(x, 1.0 if j == i else 0.0) for j, x in enumerate(xs)]
        grad.append(f(*args).dot)
    return grad


class Neuron:
    """tanh(w . x + b) (or linear) built from Values."""

    def __init__(self, n_in: int, rng, nonlin: bool = True):
        self.w = [Value(rng.uniform(-1, 1)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x):
        z = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return z.tanh() if self.nonlin else z

    def parameters(self) -> list[Value]:
        return self.w + [self.b]


class ScalarMLP:
    """A small MLP of Neurons: tanh hidden layers, linear output layer."""

    def __init__(self, sizes: list[int], seed: int = 0):
        import random
        rng = random.Random(seed)
        self.layers = [[Neuron(m, rng, nonlin=i < len(sizes) - 2) for _ in range(n)]
                       for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:]))]

    def __call__(self, x):
        for layer in self.layers:
            x = [neuron(x) for neuron in layer]
        return x[0] if len(x) == 1 else x

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for n in layer for p in n.parameters()]
