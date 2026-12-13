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


def fit_power_law_fixed_floor(x, y, floor: float) -> tuple[float, float]:
    """Fit y = floor + a * x^(-alpha) with the floor given. Returns (a, alpha)."""
    y = np.asarray(y, float)
    if np.any(y <= floor):
        raise ValueError("every y must be above the floor")
    return fit_power_law(x, y - floor)


def fit_power_law_with_floor(x, y) -> tuple[float, float, float]:
    """Fit y = E + a * x^(-alpha) by bounded nonlinear least squares. Returns (E, a, alpha).

    E is constrained to [0, min(y)), alpha to (0, 2]. With few points the fit often sits on a bound,
    which is the point: the floor is poorly determined by data far above it.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4:
        raise ValueError("need >= 4 points to fit three parameters")
    x0 = float(np.exp(np.log(x).mean()))

    def f(x, E, a, alpha):          # a is the excess loss at the geometric-mean size x0
        return E + a * (x / x0) ** (-alpha)

    lo, hi = [0.0, 1e-9, 1e-3], [float(y.min()) * (1 - 1e-9), 10 * float(y.max()), 2.0]
    p0 = [0.5 * float(y.min()), float(y.mean()) - 0.5 * float(y.min()), 0.3]
    (E, a0, alpha), _ = curve_fit(f, x, y, p0=p0, bounds=(lo, hi), maxfev=20_000)
    return float(E), float(a0 * x0**alpha), float(alpha)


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


def epochs_per_source(tokens_by_source: dict[str, float], weights: dict[str, float], total_tokens: float) -> dict[str, float]:
    """Passes over each source when `total_tokens` are drawn with the given mixture weights.

    epochs = weight * total_tokens / tokens_in_source (weights need not sum exactly to 1)."""
    if set(tokens_by_source) != set(weights):
        raise ValueError("tokens_by_source and weights must name the same sources")
    return {k: weights[k] * total_tokens / tokens_by_source[k] for k in tokens_by_source}


def pretraining_cost(n_params: float, n_tokens: float, peak_flops: float, mfu: float,
                     price_per_gpu_hour: float) -> dict[str, float]:
    """Back-of-envelope cost of a run: C = 6ND, GPU-seconds = C / (peak_flops * mfu), then dollars.

    Every input is an assumption: peak_flops is the accelerator's peak FLOP/s, mfu the fraction of it
    actually used (model FLOPs utilisation, 0 < mfu <= 1)."""
    if not 0 < mfu <= 1:
        raise ValueError("mfu must be in (0, 1]")
    flops = training_flops(n_params, n_tokens)
    gpu_hours = flops / (peak_flops * mfu) / 3600.0
    return {"flops": flops, "gpu_hours": gpu_hours, "dollars": gpu_hours * price_per_gpu_hour}


def token_accuracy_power_law(n_params, a: float = 0.6, alpha: float = 0.15, n_ref: float = 1e6):
    """Illustrative smooth per-token accuracy p(N) = 1 - a (N / n_ref)^(-alpha). Constants are made up."""
    return 1.0 - a * (np.asarray(n_params, dtype=float) / n_ref) ** (-alpha)


def exact_match_from_token_accuracy(p, length: int):
    """Chance that all `length` tokens of an answer are right, if each is right independently: p ** length."""
    return np.asarray(p, dtype=float) ** length


def first_size_above(sizes, values, threshold: float) -> float | None:
    """Smallest size whose metric value reaches `threshold` (None if never)."""
    for n, v in zip(sizes, values):
        if v >= threshold:
            return float(n)
    return None
