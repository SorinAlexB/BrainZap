"""Moment generating functions, transformations and order statistics: moments from an MGF by numeric
differentiation, MGFs of sums of independent variables, convolution of densities, the change-of-variables
formula and Box-Muller, order statistics of uniforms (Beta distributions) and of exponentials (the
memoryless race), and the Beta-Gamma connection. Chapter 3.20."""
from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------- MGFs
def empirical_mgf(x: np.ndarray, t: float) -> float:
    return float(np.mean(np.exp(t * x)))


MGFS = {
    "normal": lambda t, mu=0.0, s=1.0: math.exp(mu * t + 0.5 * s * s * t * t),
    "exponential": lambda t, lam=1.0: lam / (lam - t),
    "poisson": lambda t, lam=1.0: math.exp(lam * (math.exp(t) - 1)),
    "bernoulli": lambda t, p=0.5: 1 - p + p * math.exp(t),
}


def moments_from_mgf(M, k_max: int = 4, h: float = 1e-2) -> list[float]:
    """E[X^k] = M^(k)(0), by central finite differences of order k."""
    out = []
    for k in range(1, k_max + 1):
        total = sum((-1) ** j * math.comb(k, j) * M((k / 2 - j) * h) for j in range(k + 1))
        out.append(total / h ** k)
    return out


# ---------------------------------------------------------------- convolution
def convolve_densities(f, g, grid: np.ndarray) -> np.ndarray:
    """Density of X + Y for independent X, Y with densities f, g evaluated on a uniform grid starting at 0:
    (f * g)(z) = ∫ f(x) g(z - x) dx, approximated by a discrete convolution."""
    dx = grid[1] - grid[0]
    return np.convolve(f(grid), g(grid))[: len(grid)] * dx


def gamma_pdf(x, k: float, lam: float = 1.0):
    x = np.asarray(x, dtype=float)
    return np.where(x > 0, lam ** k * x ** (k - 1) * np.exp(-lam * x) / math.gamma(k), 0.0)


# ---------------------------------------------------------------- change of variables
def box_muller(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two independent standard normals from two uniforms: R = sqrt(-2 ln U1) is the radius (R²/2 is
    Exp(1)), Θ = 2π U2 the angle; the Jacobian of (R, Θ) -> (X, Y) makes X and Y independent N(0, 1)."""
    rng = np.random.default_rng(seed)
    u1, u2 = rng.random(n), rng.random(n)
    r = np.sqrt(-2 * np.log(1 - u1))
    return r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)


def transformed_density(f_x, g_inv, g_inv_prime, y):
    """Density of Y = g(X) for monotone g: f_Y(y) = f_X(g⁻¹(y)) |d g⁻¹(y) / dy|."""
    return f_x(g_inv(y)) * np.abs(g_inv_prime(y))


def lognormal_density(y, mu=0.0, s=1.0):
    phi = lambda z: np.exp(-0.5 * ((z - mu) / s) ** 2) / (s * math.sqrt(2 * math.pi))
    return transformed_density(phi, np.log, lambda v: 1 / v, y)


# ---------------------------------------------------------------- order statistics
def uniform_order_stats(n: int, sims: int, seed: int = 0) -> np.ndarray:
    """Sorted samples of n uniforms, one row per simulation."""
    return np.sort(np.random.default_rng(seed).random((sims, n)), axis=1)


def beta_mean_var(a: float, b: float) -> tuple[float, float]:
    return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))


def exponential_race(rates, sims: int, seed: int = 0):
    """Independent exponential clocks with the given rates: the minimum is Exp(sum of rates), and clock i
    rings first with probability rate_i / sum. Returns (minimum times, index of the winner)."""
    rng = np.random.default_rng(seed)
    T = rng.exponential(1 / np.asarray(rates), size=(sims, len(rates)))
    return T.min(1), T.argmin(1)


def beta_from_gammas(a: float, b: float, sims: int, seed: int = 0) -> np.ndarray:
    """Bank-post office story: X ~ Gamma(a), Y ~ Gamma(b) independent; X / (X + Y) ~ Beta(a, b), and it is
    independent of X + Y."""
    rng = np.random.default_rng(seed)
    X, Y = rng.gamma(a, size=sims), rng.gamma(b, size=sims)
    return X / (X + Y), X + Y
