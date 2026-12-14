"""Poisson regression by IRLS on count data, sum coding, dispersion (chapter 3.16, Step 7)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sum_coding(codes, n_levels: int) -> np.ndarray:
    """Sum-to-zero (deviation) coding of integer codes 0..n_levels-1: n_levels - 1 columns.

    Column j is +1 for level j, -1 for the last level and 0 otherwise. The dropped last level has
    coefficient minus the sum of the others, so the level effects add up to zero.
    """
    codes = np.asarray(codes, dtype=int)
    out = np.zeros((len(codes), n_levels - 1))
    for j in range(n_levels - 1):
        out[codes == j, j] = 1.0
    out[codes == n_levels - 1, :] = -1.0
    return out


@dataclass
class PoissonFit:
    coef: np.ndarray
    cov: np.ndarray            # inverse Fisher information, (X' W X)^-1
    mu: np.ndarray             # fitted means
    n_iter: int
    deviance: float

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))


def poisson_irls(X, y, offset=None, max_iter: int = 50, tol: float = 1e-10) -> PoissonFit:
    """Maximum likelihood for y ~ Poisson(exp(X b + offset)) by iteratively reweighted least squares.

    Each step solves a weighted least-squares problem with weights mu and working response
    z = eta - offset + (y - mu) / mu, which is Newton's method for the canonical log link.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, dtype=float)
    mu = y + 0.5                                  # safe start, keeps log finite when y = 0
    eta = np.log(mu)
    beta = np.zeros(X.shape[1])
    for it in range(1, max_iter + 1):
        z = eta - off + (y - mu) / mu
        XtW = X.T * mu
        new = np.linalg.solve(XtW @ X, XtW @ z)
        eta = X @ new + off
        mu = np.exp(eta)
        done = np.max(np.abs(new - beta)) < tol
        beta = new
        if done:
            break
    cov = np.linalg.inv((X.T * mu) @ X)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 2 * np.where(y > 0, y * np.log(y / mu), 0.0) - 2 * (y - mu)
    return PoissonFit(beta, cov, mu, it, float(d.sum()))


def pearson_dispersion(y, mu, n_params: int) -> float:
    """Pearson chi-square divided by residual degrees of freedom; about 1 when the Poisson variance mu is right."""
    y, mu = np.asarray(y, dtype=float), np.asarray(mu, dtype=float)
    return float(((y - mu) ** 2 / mu).sum() / (len(y) - n_params))


def quasi_poisson_se(fit: PoissonFit, y) -> np.ndarray:
    """Poisson standard errors scaled by the square root of the Pearson dispersion."""
    return fit.se * np.sqrt(pearson_dispersion(y, fit.mu, len(fit.coef)))


def binned_variance_check(mu, y, n_bins: int = 10) -> np.ndarray:
    """Rows (mean fitted mu, mean squared residual (y - mu)^2) over quantile bins of mu.

    For Poisson data the two columns agree: the variance equals the mean in every bin.
    """
    mu, y = np.asarray(mu, dtype=float), np.asarray(y, dtype=float)
    edges = np.quantile(mu, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, mu, side="right") - 1, 0, n_bins - 1)
    return np.array([[mu[b == k].mean(), ((y[b == k] - mu[b == k]) ** 2).mean()] for k in range(n_bins)])


def simulate_rentals(n: int = 8000, seed: int = 7, nb_size: float | None = None) -> dict:
    """Synthetic hourly bike-rental counts with hour, month, weather and temperature effects.

    Counts are Poisson with mean mu, or negative binomial (variance mu + mu^2 / nb_size) when nb_size is given.
    """
    rng = np.random.default_rng(seed)
    hour, month = rng.integers(0, 24, n), rng.integers(0, 12, n)
    weather = rng.choice(3, n, p=[0.6, 0.3, 0.1])          # 0 clear, 1 cloudy, 2 rain
    temp = rng.normal(15, 8, n)
    h = np.arange(24)
    h_curve = (1.2 * np.sin((h - 6) / 24 * 2 * np.pi) + 0.8 * np.exp(-0.5 * ((h - 8) / 1.5) ** 2)
               + 0.8 * np.exp(-0.5 * ((h - 17.5) / 1.5) ** 2))
    h_curve = h_curve - h_curve.mean()
    m_curve = 0.5 * np.sin((np.arange(12) - 3) / 12 * 2 * np.pi)
    w_curve = np.array([0.0, -0.25, -0.9])
    eta = 3.2 + h_curve[hour] + m_curve[month] + w_curve[weather] + 0.03 * (temp - 15)
    mu = np.exp(eta)
    y = rng.poisson(mu) if nb_size is None else rng.negative_binomial(nb_size, nb_size / (nb_size + mu))
    return dict(hour=hour, month=month, weather=weather, temp=temp, mu=mu, y=y)


def rental_design(d: dict) -> np.ndarray:
    """Intercept, sum-coded hour (23 columns), sum-coded month (11), sum-coded weather (2), temperature in 10-degree units."""
    return np.column_stack([np.ones(len(d["y"])), sum_coding(d["hour"], 24), sum_coding(d["month"], 12),
                            sum_coding(d["weather"], 3), (d["temp"] - 15) / 10])
