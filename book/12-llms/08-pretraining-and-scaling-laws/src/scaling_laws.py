"""Scaling-law arithmetic and fitting from chapter 12.8.

- training compute C ~ 6 N D (N parameters, D training tokens)
- power-law fits L(N) = a * N^(-alpha) (+ E, an irreducible loss)
- the Chinchilla parametric loss L(N, D) = E + A / N^alpha + B / D^beta and its
  compute-optimal allocation
- the warmup + cosine learning-rate schedule used for pretraining
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import curve_fit

# Hoffmann et al. (2022), "Approach 3" fit of L(N, D) = E + A/N^alpha + B/D^beta.
CHINCHILLA = {"E": 1.69, "A": 406.4, "B": 410.7, "alpha": 0.34, "beta": 0.28}


# Besiroglu et al. (2024), "Chinchilla scaling: a replication attempt": a refit of the same form to the
# data of Hoffmann et al. Its optimum is consistent with the paper's other two approaches.
REPLICATION = {"E": 1.8172, "A": 482.01, "B": 2085.43, "alpha": 0.3478, "beta": 0.3658}


def training_flops(n_params: float, n_tokens: float) -> float:
    """Approximate training compute: 2 N D for the forward pass, 4 N D for the backward pass."""
    return 6.0 * n_params * n_tokens


def fit_power_law(x, y) -> tuple[float, float]:
    """Fit y = a * x^(-alpha) by least squares on log y = log a - alpha log x. Returns (a, alpha)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("need >= 2 positive points")
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return float(np.exp(intercept)), float(-slope)


def fit_power_law_with_floor(x, y, p0=None) -> tuple[float, float, float]:
    """Fit y = E + a * x^(-alpha) by nonlinear least squares. Returns (E, a, alpha)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4:
        raise ValueError("need >= 4 points to fit three parameters with any confidence")

    def f(x, E, log_a, alpha):
        return E + np.exp(log_a) * x ** (-alpha)

    if p0 is None:
        p0 = (0.5 * y.min(), math.log(max(y.max() - 0.5 * y.min(), 1e-6)) + 0.3 * math.log(x.min()), 0.3)
    (E, log_a, alpha), _ = curve_fit(f, x, y, p0=p0, maxfev=20_000)
    return float(E), float(math.exp(log_a)), float(alpha)


def chinchilla_loss(n_params, n_tokens, E=CHINCHILLA["E"], A=CHINCHILLA["A"], B=CHINCHILLA["B"],
                    alpha=CHINCHILLA["alpha"], beta=CHINCHILLA["beta"]):
    """L(N, D) = E + A / N^alpha + B / D^beta (loss in nats per token on the paper's data)."""
    return E + A / np.power(n_params, alpha) + B / np.power(n_tokens, beta)


def chinchilla_optimal(compute: float, A=CHINCHILLA["A"], B=CHINCHILLA["B"],
                       alpha=CHINCHILLA["alpha"], beta=CHINCHILLA["beta"]) -> tuple[float, float]:
    """Minimise L(N, D) subject to 6 N D = compute. Returns (N_opt, D_opt).

    Setting dL/dN = 0 along D = C / (6N) gives
    N_opt = G (C/6)^(beta/(alpha+beta)), D_opt = (C/6) / N_opt, G = (alpha A / (beta B))^(1/(alpha+beta)).
    """
    G = (alpha * A / (beta * B)) ** (1.0 / (alpha + beta))
    n = G * (compute / 6.0) ** (beta / (alpha + beta))
    return float(n), float(compute / 6.0 / n)


def tokens_per_param_rule(compute: float, ratio: float = 20.0) -> tuple[float, float]:
    """The '20 tokens per parameter' heuristic: D = ratio * N and 6 N D = C."""
    n = math.sqrt(compute / (6.0 * ratio))
    return n, ratio * n


def warmup_cosine(step: int, total: int, peak_lr: float, warmup: int, final_frac: float = 0.1) -> float:
    """Linear warmup to peak_lr over `warmup` steps, then cosine decay to final_frac * peak_lr."""
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak_lr * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * progress)))
