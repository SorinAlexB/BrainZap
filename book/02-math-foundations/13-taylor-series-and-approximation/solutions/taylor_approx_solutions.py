"""Reference solutions for the chapter 2.13 exercises.

Exercise 1. cos x = 1 - x^2/2 + x^4/24 - ...; T_4(0.5) = 1 - 0.125 + 0.0026042 = 0.8776042.
  T_4 = T_5, so the error is |cos^(6)(xi)| 0.5^6 / 6! <= 0.5^6 / 720 = 2.17e-5.
  True error: |cos 0.5 - 0.8776042| = 2.16e-5, just inside the bound, because
  |cos^(6)(xi)| = |cos xi| is close to 1 for xi in (0, 0.5).

Exercise 2. f(x) = sqrt(1 + x): f(0) = 1, f'(0) = 1/2, so sqrt(1.1) ~ 1.05.
  f''(x) = -(1/4)(1 + x)^(-3/2), largest in size at x = 0, so
  |error| <= (1/4) x^2 / 2 = x^2 / 8 = 0.00125 at x = 0.1. True error 0.00119.

Exercise 3. Every partial derivative of e^(x + 2y) is e^(x + 2y) times 2^(number of y's):
  grad = (1, 2), H = [[1, 2], [2, 4]] at the origin, so
  T_2(x, y) = 1 + x + 2y + (x^2 + 4xy + 4y^2)/2 = 1 + s + s^2/2 with s = x + 2y.

Exercise 4. g = A x, so f(x - eta g) - f(x) = -eta g^T g + (eta^2 / 2) g^T A g.
  This is < 0 iff eta < 2 g^T g / (g^T A g). The Rayleigh quotient g^T A g / g^T g lies in
  [lambda_min, lambda_max], and g = A x ranges over every non-zero vector, so the condition holds
  for every x exactly when eta < 2 / lambda_max. At eta = 2/lambda_max, x along the top
  eigenvector gives f unchanged (the iterate flips sign), so the inequality is strict.

Exercise 5. f'(x) = (e^x - e^-x)/(e^x + e^-x) = tanh x and f''(x) = 1 - tanh^2 x = 1/cosh^2 x.
  Newton: x - tanh x cosh^2 x = x - sinh x cosh x = x - sinh(2x)/2.
  From 0.5 the iterates go 0.5 -> -0.0876 -> 0.00045 -> ~0: very fast convergence.
  From 1.5 they go 1.5 -> -3.51 -> 275.6 -> -6e238 -> overflow: f is nearly linear far from 0, its
  curvature f'' is tiny, so the quadratic model is a very flat bowl whose minimum lies far
  away, and each step overshoots more. Newton needs a step-size control (line search or
  trust region) away from the minimum.
"""
from __future__ import annotations

import math

import numpy as np


def cos_taylor(x: float, n: int) -> float:
    return sum((-1) ** (k // 2) * x**k / math.factorial(k) for k in range(0, n + 1, 2))


def cos_error_bound(x: float) -> float:
    """Bound for |cos x - T_4(x)| using T_4 = T_5 and |cos^(6)| <= 1."""
    return abs(x) ** 6 / math.factorial(6)


def sqrt_linear(x: float) -> float:
    return 1.0 + x / 2.0


def sqrt_linear_bound(x: float) -> float:
    """For x >= 0: max |f''| on [0, x] is 1/4 (at 0), so the error is at most x^2 / 8."""
    return x * x / 8.0


def exp_x2y_quadratic(h) -> float:
    x, y = h
    return 1 + x + 2 * y + 0.5 * (x * x + 4 * x * y + 4 * y * y)


def max_safe_step(A) -> float:
    return 2.0 / float(np.linalg.eigvalsh(np.asarray(A, dtype=float)).max())


def step_decreases(A, x, eta: float) -> bool:
    A, x = np.asarray(A, dtype=float), np.asarray(x, dtype=float)
    f = lambda v: 0.5 * v @ A @ v
    return bool(f(x - eta * (A @ x)) < f(x))


def newton_logcosh(x0: float, steps: int) -> list[float]:
    xs = [x0]
    for _ in range(steps):
        x = xs[-1]
        if abs(x) > 300:          # sinh would overflow; the method has diverged
            xs.append(math.copysign(math.inf, -x))
            break
        xs.append(x - math.sinh(2 * x) / 2)
    return xs
