"""Horizons, hierarchies and residual models for demand forecasting (chapter 6.19, step 10)."""
from __future__ import annotations

import numpy as np

from arima_scratch import ARIMA


# ------------------------------------------------------------------ aggregation
def total_relative_error(n_households: int, days: int = 3000, mean: float = 10.0, sd: float = 4.0, seed: int = 0) -> float:
    """Households have independent daily loads around a known mean. Forecast every household (and so the total) by its
    mean; the relative error of the total is RMSE(total) / mean(total), which shrinks like 1/sqrt(n)."""
    r = np.random.default_rng(seed)
    total = (mean + sd * r.normal(size=(days, n_households))).sum(axis=1)
    return float(np.sqrt(np.mean((total - n_households * mean) ** 2)) / (n_households * mean))


# ------------------------------------------------------------------ hierarchy
def make_regions(n_weeks: int = 60, shares=(0.5, 0.3, 0.2), seed: int = 0) -> np.ndarray:
    """Daily demand of three regions (columns): a shared weekly pattern, a region-specific level, independent noise."""
    r = np.random.default_rng(seed)
    week = np.tile([1.0, 1.05, 1.1, 1.08, 1.12, 0.8, 0.7], n_weeks)
    return np.column_stack([1000 * s * week * (1 + 0.04 * r.normal(size=len(week))) for s in shares])


def weekday_mean_forecast(y: np.ndarray, h: int, weeks: int) -> np.ndarray:
    """Forecast the next h days as the mean of the same weekday over the last `weeks` weeks (y length a multiple of 7)."""
    last = y[-7 * weeks:].reshape(weeks, 7).mean(axis=0)
    return np.array([last[i % 7] for i in range(h)])


def incoherence(children_fc: np.ndarray, total_fc: np.ndarray) -> np.ndarray:
    """total forecast minus the sum of the children forecasts, per day (zero for a coherent set)."""
    return total_fc - children_fc.sum(axis=1)


def bottom_up(children_fc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the child forecasts; the total is their sum."""
    return children_fc, children_fc.sum(axis=1)


def top_down(total_fc: np.ndarray, children_history: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the total forecast; split it by each child's historical share of the total."""
    shares = children_history.sum(axis=0) / children_history.sum()
    return total_fc[:, None] * shares[None, :], total_fc


def split_by_profile(daily_total: np.ndarray, profile: np.ndarray) -> np.ndarray:
    """Temporal top-down: split each daily value into len(profile) slots using an average daily profile (sums to 1)."""
    return daily_total[:, None] * (np.asarray(profile) / np.sum(profile))[None, :]


# ------------------------------------------------------------------ two-stage model
def make_load(n_days: int = 1500, seed: int = 0):
    """Daily load = yearly cycle + weekday effect + heating when cold + AR(1) noise that lasts a few days."""
    r = np.random.default_rng(seed)
    t = np.arange(n_days)
    temp = 12 - 9 * np.cos(2 * np.pi * t / 365.25) + 2.5 * r.normal(size=n_days)
    weekday = t % 7
    wk = np.array([4.0, 4.5, 4.6, 4.4, 4.0, -4.0, -6.0])[weekday]
    noise = np.zeros(n_days)
    for i in range(1, n_days):
        noise[i] = 0.75 * noise[i - 1] + 1.6 * r.normal()
    load = 100 + wk + 1.3 * np.maximum(15 - temp, 0) + noise
    return t, weekday, temp, load


def design(t, weekday, temp, n_harmonics: int = 3) -> np.ndarray:
    """Smooth day-of-year terms (Fourier), weekday dummies, and the heating shape of temperature."""
    cols = [np.ones(len(t))]
    for k in range(1, n_harmonics + 1):
        cols += [np.sin(2 * np.pi * k * t / 365.25), np.cos(2 * np.pi * k * t / 365.25)]
    cols += [(weekday == d).astype(float) for d in range(1, 7)]
    cols += [np.maximum(15 - temp, 0)]
    return np.column_stack(cols)


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    A = X.T @ X + lam * np.eye(X.shape[1])
    A[0, 0] -= lam                                       # leave the intercept unpenalised
    return np.linalg.solve(A, X.T @ y)


def two_stage_forecast(train_slice, test_slice, data, h: int, p: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Stage 1: ridge on the smooth design (uses the known weather for the next h days). Stage 2: an AR model on stage-1
    residuals carries the recent departure forward. Returns (stage-1-only forecast, two-stage forecast) for the h days
    that start at test_slice."""
    t, weekday, temp, load = data
    X = design(t, weekday, temp)
    w = ridge_fit(X[train_slice], load[train_slice])
    base = X[test_slice][:h] @ w
    resid = load[train_slice] - X[train_slice] @ w
    carry = ARIMA(p, 0, 0).fit(resid).forecast(h)
    return base, base + carry
