"""Reference solutions for the chapter 8.4 exercises.

Exercise 1. |x| has no derivative at 0 (the left and right slopes are -1 and
+1). Any value in [-1, 1] is a valid subgradient; PyTorch returns 0
(the sign function at 0), and so does abs_value here.

Exercise 2. f(a) = a*a + a, so f'(a) = 2a + 1 = 7 at a = 3. With '=' each
use of a overwrites the previous contribution instead of adding to it. The
addition node runs first and sets a.grad = 1; then the product node sets
a.grad = a * 1 = 3, twice (once for each factor). The result is 3, the
contribution of one factor alone, instead of 3 + 3 + 1 = 7.

Exercise 3. Forward mode needs one pass per input (3 here); reverse mode one
backward pass per output (2 here). For R^1000 -> R^2, reverse mode: 2 passes
instead of 1000.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits

from scalar_autograd import Dual, Value
from tensor_autograd import Tensor, cross_entropy


def sin_value(v: Value) -> Value:
    out = Value(math.sin(v.data), (v,), "sin")

    def _backward():
        v.grad += math.cos(v.data) * out.grad
    out._backward = _backward
    return out


def abs_value(v: Value) -> Value:
    out = Value(abs(v.data), (v,), "abs")

    def _backward():
        sign = (v.data > 0) - (v.data < 0)
        v.grad += sign * out.grad
    out._backward = _backward
    return out


class _Overwriting(Value):
    """Value whose + and * use '=' in their backward rules (the bug)."""

    def __add__(self, other):
        out = _Overwriting(self.data + other.data, (self, other))

        def _backward():
            self.grad = out.grad
            other.grad = out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        out = _Overwriting(self.data * other.data, (self, other))

        def _backward():
            self.grad = other.data * out.grad
            other.grad = self.data * out.grad
        out._backward = _backward
        return out


def overwrite_bug_demo() -> tuple[float, float]:
    a = Value(3.0)
    (a * a + a).backward()
    b = _Overwriting(3.0)
    (b * b + b).backward()
    return a.grad, b.grad


def _dual_sin(d: Dual) -> Dual:
    return Dual(math.sin(d.val), math.cos(d.val) * d.dot)


def jacobian_forward(x) -> np.ndarray:
    J = np.zeros((2, 3))
    for i in range(3):
        d = [Dual(xi, 1.0 if j == i else 0.0) for j, xi in enumerate(x)]
        f1 = d[0] * d[1] + _dual_sin(d[2])
        f2 = d[0] * d[0] * d[2]
        J[0, i], J[1, i] = f1.dot, f2.dot
    return J


def jacobian_reverse(x) -> np.ndarray:
    J = np.zeros((2, 3))
    for row in range(2):
        v = [Value(xi) for xi in x]
        f = v[0] * v[1] + sin_value(v[2]) if row == 0 else v[0] * v[0] * v[2]
        f.backward()
        J[row] = [vi.grad for vi in v]
    return J


def tensor_max(t: Tensor, axis: int) -> Tensor:
    idx = t.data.argmax(axis=axis)
    out = Tensor(t.data.max(axis=axis), (t,), "max")

    def _backward():
        g = np.zeros_like(t.data)
        np.put_along_axis(g, np.expand_dims(idx, axis), np.expand_dims(out.grad, axis), axis=axis)
        t.grad += g
    out._backward = _backward
    return out


def compare_with_torch(steps: int = 10) -> float:
    X, y = load_digits(return_X_y=True)
    X, y = X[:256] / 16.0, y[:256]
    rng = np.random.default_rng(0)
    init = [rng.normal(0, 0.125, (64, 16)), np.zeros(16), rng.normal(0, 0.25, (16, 10)), np.zeros(10)]

    ours = [Tensor(a.copy()) for a in init]
    for _ in range(steps):
        loss = cross_entropy((Tensor(X) @ ours[0] + ours[1]).relu() @ ours[2] + ours[3], y)
        loss.backward()
        for p in ours:
            p.data -= 0.5 * p.grad

    l1, l2 = torch.nn.Linear(64, 16).double(), torch.nn.Linear(16, 10).double()
    with torch.no_grad():
        l1.weight.copy_(torch.from_numpy(init[0].T.copy()))
        l1.bias.copy_(torch.from_numpy(init[1]))
        l2.weight.copy_(torch.from_numpy(init[2].T.copy()))
        l2.bias.copy_(torch.from_numpy(init[3]))
    opt = torch.optim.SGD(list(l1.parameters()) + list(l2.parameters()), lr=0.5)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(l2(torch.relu(l1(Xt))), yt).backward()
        opt.step()
    theirs = [l1.weight.detach().numpy().T, l1.bias.detach().numpy(),
              l2.weight.detach().numpy().T, l2.bias.detach().numpy()]
    return float(max(np.abs(o.data - t).max() for o, t in zip(ours, theirs)))
