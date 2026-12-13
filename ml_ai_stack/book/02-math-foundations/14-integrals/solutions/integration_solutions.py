"""Reference solutions for the chapter 2.14 exercises.

Exercise 1. F(x) = x^3 - x^2 + x, so the integral is F(2) - F(0) = 8 - 4 + 2 = 6.
  f'' = 6, so the midpoint error is (b - a) h^2 f'' / 24 = 2 * 0.2^2 * 6 / 24 = 0.02
  (exact minus estimate); the midpoint estimate is 5.98.

Exercise 2. P = integral_0^2 e^-x dx = 1 - e^-2 = 0.864665.

Exercise 3. Simpson's rule integrates cubics exactly; its error is O(h^4), so doubling n
  divides it by about 2^4 = 16.

Exercise 4. Each sample contributes 4 * 1{inside}, a scaled Bernoulli(p = pi/4) value with
  variance 16 p (1 - p) = 2.697, so sigma = 1.642 and the standard error is 1.642 / sqrt(N).
  SE < 0.001 needs N > (1.642 / 0.001)^2, about 2.7 million samples.

Exercise 5. The estimate is 2^d times the hit fraction q = V_d / 2^d. Its relative standard
  error is sqrt((1 - q) / (q N)), which explodes as q -> 0: in 10 dimensions only 0.25% of the
  cube lies in the ball, in 15 dimensions about 0.001%. The 1/sqrt(N) rate is unchanged, but
  the constant in front grows like 1/sqrt(q). Sampling from a better-matched distribution
  (importance sampling) is the cure.
"""
from __future__ import annotations

import math

import numpy as np

from integration import monte_carlo, riemann_sum, trapezoid


def exercise1():
    exact = 8.0 - 4.0 + 2.0
    est = riemann_sum(lambda x: 3 * x**2 - 2 * x + 1, 0.0, 2.0, 10, "midpoint")
    h = 0.2
    predicted = 2.0 * h**2 * 6.0 / 24.0
    return exact, est, predicted


def prob_wait_at_most(t: float, n: int) -> tuple[float, float]:
    """Return (exact, trapezoid estimate) of P(X <= t) for density e^-x."""
    return 1.0 - math.exp(-t), trapezoid(lambda x: np.exp(-x), 0.0, t, n)


def simpson(f, a: float, b: float, n: int) -> float:
    if n < 2 or n % 2:
        raise ValueError("n must be even and at least 2")
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return float(h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))


def estimate_pi(n: int, seed: int = 0) -> tuple[float, float]:
    inside = lambda pts: (np.sum(pts**2, axis=1) <= 1.0).astype(float)
    est, se = monte_carlo(inside, [0.0, 0.0], [1.0, 1.0], n, np.random.default_rng(seed))
    return 4 * est, 4 * se


def samples_for_pi_se(target: float) -> int:
    p = math.pi / 4
    sigma = 4 * math.sqrt(p * (1 - p))
    return math.ceil((sigma / target) ** 2)


def ball_volume_exact(d: int) -> float:
    return math.pi ** (d / 2) / math.gamma(d / 2 + 1)


def ball_volume_mc(d: int, n: int, seed: int = 0) -> tuple[float, float]:
    inside = lambda pts: (np.sum(pts**2, axis=1) <= 1.0).astype(float)
    return monte_carlo(inside, -np.ones(d), np.ones(d), n, np.random.default_rng(seed))
