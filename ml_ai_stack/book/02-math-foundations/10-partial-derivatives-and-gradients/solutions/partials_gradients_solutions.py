"""Reference solutions for the chapter 2.10 exercises.

Exercise 1. Freeze the other variables each time:
  df/dx = 2xy + z e^(xz),  df/dy = x^2 + z^3,  df/dz = 3yz^2 + x e^(xz).

Exercise 2. grad f = (2x, 4y) = (2, 4) at (1, 1). With u = (3, 4)/5:
  D_u f = (2*3 + 4*4)/5 = 22/5 = 4.4. Steepest direction (2, 4)/|(2, 4)| = (1, 2)/sqrt(5),
  largest rate |(2, 4)| = sqrt(20) = 2 sqrt(5), about 4.472.

Exercise 3. At (2, 1): cos t = sin t = 1/sqrt(2). The tangent is the t-derivative
  (-2 sqrt(2) sin t, sqrt(2) cos t) = (-2, 1). grad f = (2x, 8y) = (4, 8), and
  (-2)(4) + (1)(8) = 0.

Exercise 4. Let z = w.x and p = sigma(z). dL/dp = -y/p + (1 - y)/(1 - p)
  = (p - y) / (p (1 - p)). dp/dz = p (1 - p). So dL/dz = p - y, and dz/dw_j = x_j,
  giving grad L = (p - y) x.

Exercise 5. (a) f(h, 0) = 0 and f(0, h) = 0 for all h, so both difference
  quotients are 0 and both partials are 0. (b) f(t/sqrt2, t/sqrt2) = (t^2/2)/(t^2) = 1/2,
  so the quotient is (1/2 - 0)/t = 1/(2t), which blows up as t -> 0.

Exercise 6. Taking imaginary parts of the expansion, Im f(x + ih)/h = f'(x) - h^2 f'''(x)/6 + ...;
  with h = 1e-20 the error term is far below machine precision.
"""
from __future__ import annotations

import math

import numpy as np


def exercise1_grad(v) -> np.ndarray:
    x, y, z = v
    return np.array([2 * x * y + z * math.exp(x * z), x**2 + z**3,
                     3 * y * z**2 + x * math.exp(x * z)])


def exercise1_f(v) -> float:
    x, y, z = v
    return x**2 * y + y * z**3 + math.exp(x * z)


def exercise2():
    """Return (directional derivative along (3, 4), steepest unit direction, max rate)."""
    grad = np.array([2.0, 4.0])
    u = np.array([3.0, 4.0]) / 5.0
    return float(grad @ u), grad / np.linalg.norm(grad), float(np.linalg.norm(grad))


def ellipse_tangent_check():
    """Return (tangent vector at (2, 1), its dot product with grad f there)."""
    t = math.pi / 4
    tangent = np.array([-2 * math.sqrt(2) * math.sin(t), math.sqrt(2) * math.cos(t)])
    grad = np.array([2 * 2.0, 8 * 1.0])
    return tangent, float(tangent @ grad)


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def logistic_loss(w, x, y) -> float:
    p = _sigmoid(float(np.dot(w, x)))
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def logistic_grad(w, x, y) -> np.ndarray:
    p = _sigmoid(float(np.dot(w, x)))
    return (p - y) * np.asarray(x, dtype=float)


def counterexample_f(v) -> float:
    x, y = v
    if x == 0 and y == 0:
        return 0.0
    return x * y / (x**2 + y**2)


def diagonal_quotient(t: float) -> float:
    """[f(t u) - f(0)] / t along u = (1, 1)/sqrt(2)."""
    u = np.array([1.0, 1.0]) / math.sqrt(2)
    return (counterexample_f(t * u) - counterexample_f((0.0, 0.0))) / t


def complex_step_gradient(f, x, h: float = 1e-20) -> np.ndarray:
    """Gradient by the complex-step method: Im f(x + i h e_k) / h for each k."""
    x = np.asarray(x, dtype=complex)
    out = np.empty(x.size)
    for k in range(x.size):
        e = np.zeros(x.size, dtype=complex)
        e[k] = 1j * h
        out[k] = np.imag(f(x + e)) / h
    return out
