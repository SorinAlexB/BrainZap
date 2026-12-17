"""Forecasting with machine learning: lag features, global models, strategies and intervals.

- `make_store_panel` simulates daily sales for many stores that share a weekly
  pattern and react to promotions known in advance; some stores are new.
- `features_at` builds a feature row for a forecast made at origin t for h days
  ahead, using only data up to t (lags, rolling means, calendar, promotion on the
  target day), scaled by the store's recent level so one model fits every store.
- `fit_direct` trains one gradient-boosting model per horizon (the direct
  strategy) on many stores at once (a global model); `fit_recursive` trains a
  one-step model and feeds its own forecasts back as lags.
- `pinball_loss`, `coverage` and `conformal_interval` score and build
  probabilistic forecasts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

WEEKLY = np.array([0.95, 0.9, 0.92, 0.97, 1.08, 1.25, 1.1])        # Monday ... Sunday, shared shape


@dataclass
class Panel:
    sales: np.ndarray        # (n_stores, n_days), NaN before a store opened
    promo: np.ndarray        # (n_stores, n_days) 0/1, planned in advance
    weekday: np.ndarray      # (n_days,)
    opened: np.ndarray       # (n_stores,) first day with data


def make_store_panel(n_stores: int = 30, n_days: int = 560, n_new: int = 6, new_history: int = 84,
                     seed: int = 0) -> Panel:
    """Daily sales = level x weekly shape x yearly cycle x promotion lift x noise, with AR(1) shocks."""
    r = np.random.default_rng(seed)
    t = np.arange(n_days)
    weekday = t % 7
    level = r.lognormal(np.log(200), 0.6, n_stores)
    lift = r.uniform(1.2, 1.6, n_stores)
    sales = np.empty((n_stores, n_days))
    promo = (r.random((n_stores, n_days)) < 0.08).astype(float)
    for s in range(n_stores):
        shock = np.zeros(n_days)
        for i in range(1, n_days):
            shock[i] = 0.7 * shock[i - 1] + r.normal(0, 0.06)
        yearly = 1 + 0.12 * np.sin(2 * np.pi * (t + 30 * s) / 365.25)
        trend = 1 + r.normal(0, 0.0004) * t
        mean = level[s] * WEEKLY[weekday] * yearly * trend * np.where(promo[s] > 0, lift[s], 1.0)
        sales[s] = mean * np.exp(shock + r.normal(0, 0.05, n_days))
    opened = np.zeros(n_stores, dtype=int)
    for s in range(n_stores - n_new, n_stores):
        opened[s] = n_days - new_history
        sales[s, :opened[s]] = np.nan
    return Panel(sales, promo, weekday, opened)


LAGS = (0, 1, 6, 13)                 # days before the origin: y[t], y[t-1], y[t-6], y[t-13]


def features_at(p: Panel, s: int, t: int, h: int, history: np.ndarray | None = None,
                leak: bool = False) -> np.ndarray | None:
    """Features for store s, forecast made at the end of day t for day t + h.

    Everything is divided by the store's mean over days t-27..t, so the model sees shapes, not sizes.
    `history` overrides the store's observed sales (the recursive strategy writes forecasts into it).
    Returns None if the store does not have 28 days of history at t.
    leak=True adds a 7-day mean centred on the target day: it contains the answer and cannot exist
    at forecast time. It is here only to show what leakage looks like in a backtest.
    """
    y = p.sales[s] if history is None else history
    if t - 27 < p.opened[s] or t + h + (3 if leak else 0) >= y.shape[0]:
        return None
    window = y[t - 27:t + 1]
    scale = window.mean()
    lags = [y[t - k] / scale for k in LAGS]
    roll7 = y[t - 6:t + 1].mean() / scale
    same_weekday = y[t + h - 7 * ((h + 6) // 7)] / scale    # most recent observed day with the target's weekday
    target_day = t + h
    row = lags + [roll7, same_weekday, p.weekday[target_day], p.promo[s, target_day], p.promo[s, t]]
    if leak:
        row.append(y[target_day - 3:target_day + 4].mean() / scale)
    return np.array(row, dtype=float)


def _training_rows(p: Panel, stores, origins, h: int, leak: bool = False):
    X, y, w = [], [], []
    for s in stores:
        for t in origins:
            f = features_at(p, s, t, h, leak=leak)
            if f is None or np.isnan(p.sales[s, t + h]):
                continue
            scale = p.sales[s, t - 27:t + 1].mean()
            X.append(f)
            y.append(p.sales[s, t + h] / scale)
            w.append(scale)
    return np.array(X), np.array(y), np.array(w)


def _model(loss: str = "squared_error", quantile: float | None = None, seed: int = 0):
    kw = dict(max_iter=200, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=30, random_state=seed)
    if loss == "quantile":
        return HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **kw)
    return HistGradientBoostingRegressor(loss=loss, **kw)


def fit_direct(p: Panel, stores, origins, horizons, loss: str = "squared_error", quantile: float | None = None,
               leak: bool = False):
    """One model per horizon, trained on every (store, origin) pair: a global, direct forecaster."""
    models = {}
    for h in horizons:
        X, y, _ = _training_rows(p, stores, origins, h, leak)
        models[h] = _model(loss, quantile).fit(X, y)
    return models


def predict_direct(models, p: Panel, s: int, t: int, leak: bool = False) -> np.ndarray:
    scale = p.sales[s, t - 27:t + 1].mean()
    return np.array([models[h].predict(features_at(p, s, t, h, leak=leak)[None])[0] * scale
                     for h in sorted(models)])


def fit_recursive(p: Panel, stores, origins):
    """A single one-step-ahead model."""
    return fit_direct(p, stores, origins, [1])[1]


def predict_recursive(model, p: Panel, s: int, t: int, H: int) -> np.ndarray:
    """Forecast day t+1, write it into a copy of the history, forecast t+2 from it, and so on."""
    hist = p.sales[s].copy()
    out = []
    for k in range(H):
        f = features_at(p, s, t + k, 1, history=hist)
        scale = hist[t + k - 27:t + k + 1].mean()
        yhat = model.predict(f[None])[0] * scale
        hist[t + k + 1] = yhat
        out.append(yhat)
    return np.array(out)


def seasonal_naive(p: Panel, s: int, t: int, H: int) -> np.ndarray:
    """Same weekday last week."""
    return np.array([p.sales[s, t + h - 7 * ((h + 6) // 7)] for h in range(1, H + 1)])


def fit_local(p: Panel, s: int, origins, horizons):
    """The same direct models, trained on one store only."""
    return fit_direct(p, [s], origins, horizons)


# ---------------------------------------------------------------- probabilistic forecasts
def pinball_loss(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    """Quantile (pinball) loss: tau * (y - q) when under-forecast, (1 - tau) * (q - y) when over."""
    d = np.asarray(y) - np.asarray(q)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def conformal_interval(point: np.ndarray, calib_rel_errors: np.ndarray, level: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Split conformal interval from relative errors (actual / forecast - 1) seen on a calibration period.

    Uses the finite-sample quantile ceil((n + 1) * level) / n of the absolute relative errors.
    """
    e = np.abs(np.asarray(calib_rel_errors))
    n = len(e)
    k = min(n, int(np.ceil((n + 1) * level)))
    width = np.sort(e)[k - 1]
    return point * (1 - width), point * (1 + width)
