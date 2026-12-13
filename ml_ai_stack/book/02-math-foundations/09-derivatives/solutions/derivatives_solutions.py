"""Reference solutions for the chapter 2.9 exercises.

Exercise 1.
  (a) f'(x) = 12x^3 - 2 (power rule, linearity).
  (b) g'(x) = (e^x (1 + x^2) - e^x 2x) / (1 + x^2)^2 = e^x (x - 1)^2 / (1 + x^2)^2 (quotient rule).
  (c) h'(x) = 2x / (1 + x^2) (chain rule: outer ln u, inner 1 + x^2).
  (d) k'(x) = 3 / (2 sqrt(1 + 3x)) (chain rule: outer sqrt u, inner 1 + 3x).

Exercise 2. With a = e^x, b = e^-x: tanh = (a - b)/(a + b), and (a - b)' = a + b,
  (a + b)' = a - b. Quotient rule: tanh' = ((a + b)^2 - (a - b)^2)/(a + b)^2 = 1 - tanh^2.
  softplus(x) = ln(1 + e^x), so softplus' = e^x/(1 + e^x) = 1/(1 + e^-x) = sigma(x).
  -ln(1 - sigma(z)) = -ln(sigma(-z)) = softplus(z), whose derivative is sigma(z).

Exercise 3. D0(h) = f' + c h^2 + d h^4 + ...; D0(h/2) = f' + c h^2/4 + d h^4/16 + ...
  4 D0(h/2) - D0(h) = 3 f' + O(h^4), so R(h) = f' + O(h^4). Rounding error still grows
  like eps/h, so the best h is larger than for D0 (around 1e-3 to 1e-2) and the best error
  is near 1e-13.

Exercise 4. |x|: forward +1, backward -1, central 0; not differentiable at 0.
  ReLU: forward 1, backward 0, central 1/2; not differentiable at 0.
  x|x|: forward, backward and central quotients all equal h, which tends to 0, so it is
  differentiable at 0 with derivative 0 (its derivative is 2|x| everywhere). A gradient check at a kink compares a library's chosen
  value (PyTorch uses 0 for relu and abs at 0) with a difference quotient that averages
  the two one-sided slopes, so they disagree even though nothing is wrong.

Exercise 5. For g = x^2 - 2: x <- x - (x^2 - 2)/(2x) = (x + 2/x)/2, the Babylonian method.
  If e_k = x_k - sqrt(2), then e_{k+1} = e_k^2 / (2 x_k): the error is squared each step.
  For L(w) = sum (w x_i - y_i)^2 + 4 ln(1 + w^2): L'(w) = 2 sum x_i (w x_i - y_i) + 8w/(1 + w^2)
  and L''(w) = 2 sum x_i^2 + 8 (1 - w^2)/(1 + w^2)^2. Newton converges to w = 1.9356.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from derivatives_scratch import central_diff, sigmoid

Func = Callable[[float], float]


# Exercise 1
def f1(x):
    return 3 * x**4 - 2 * x + 7


def f1_prime(x):
    return 12 * x**3 - 2


def g1(x):
    return np.exp(x) / (1 + x**2)


def g1_prime(x):
    return np.exp(x) * (x - 1) ** 2 / (1 + x**2) ** 2


def h1(x):
    return np.log(1 + x**2)


def h1_prime(x):
    return 2 * x / (1 + x**2)


def k1(x):
    return np.sqrt(1 + 3 * x)


def k1_prime(x):
    return 3 / (2 * np.sqrt(1 + 3 * x))


# Exercise 2
def neg_log_one_minus_sigmoid_prime(z):
    """d/dz [-ln(1 - sigma(z))] = sigma(z)."""
    return sigmoid(z)


# Exercise 3
def richardson(f: Func, x: float, h: float = 1e-3) -> float:
    """[4 D0(h/2) - D0(h)] / 3, error O(h^4)."""
    return (4 * central_diff(f, x, h / 2) - central_diff(f, x, h)) / 3


# Exercise 4
def one_sided_derivatives(f: Func, x: float, h: float = 1e-6) -> tuple[float, float]:
    """(forward quotient (f(x+h) - f(x))/h, backward quotient (f(x) - f(x-h))/h)."""
    fx = f(x)
    return float((f(x + h) - fx) / h), float((fx - f(x - h)) / h)


# Exercise 5
def newton(g: Func, dg: Func, x0: float, steps: int = 6) -> list[float]:
    """Iterates x_0, x_1, ..., x_steps of x <- x - g(x)/g'(x)."""
    xs = [float(x0)]
    for _ in range(steps):
        x = xs[-1]
        d = dg(x)
        if d == 0:
            raise ZeroDivisionError("g'(x) = 0: the tangent line has no root")
        xs.append(float(x - g(x) / d))
    return xs


X_DATA = np.array([1.0, 2.0, 3.0, 4.0])
Y_DATA = np.array([2.1, 3.9, 6.2, 7.8])


def penalized_loss(w: float) -> float:
    """L(w) = sum (w x - y)^2 + 4 ln(1 + w^2), with 4 = the number of data points."""
    return float(np.sum((w * X_DATA - Y_DATA) ** 2) + len(X_DATA) * math.log(1 + w * w))


def penalized_loss_prime(w: float) -> float:
    return float(2 * np.sum(X_DATA * (w * X_DATA - Y_DATA)) + len(X_DATA) * 2 * w / (1 + w * w))


def penalized_loss_second(w: float) -> float:
    return float(2 * np.sum(X_DATA**2) + len(X_DATA) * 2 * (1 - w * w) / (1 + w * w) ** 2)


def minimize_penalized_loss(w0: float = 1.0, steps: int = 20) -> float:
    """Solve L'(w) = 0 with Newton's method."""
    return newton(penalized_loss_prime, penalized_loss_second, w0, steps)[-1]
