"""Reference solutions for the chapter 6.19 exercises.

Exercise 1 (baselines by hand). Quarterly series (period 4), 12 training values
10 12 14 11 | 11 13 15 12 | 12 14 16 13 and test values 14 15 19 14. Seasonal naive
repeats the last year: 12 14 16 13, errors 2 1 3 1, MAE = 7/4 = 1.75. The in-sample
seasonal-naive MAE on the training data is the mean of the eight lag-4 differences,
all equal to 1, so MASE = 1.75: worse than the in-sample seasonal naive. The plain
naive forecast repeats 13: errors 1 2 6 1, MAE = 2.5, and its scale (mean absolute
first difference of the training data) is 21/11 = 1.909, so its MASE (m = 1) = 1.310.

Exercise 2 (MA(1)). rho_1 = theta / (1 + theta^2). Since (1 - |theta|)^2 >= 0 means
1 + theta^2 >= 2 |theta|, |rho_1| <= 1/2, with equality only at theta = +-1 (a
non-invertible MA(1)). theta and 1/theta give the same ACF, which is why we insist
on the invertible one, |theta| < 1.

Exercise 3 (SES = ARIMA(0,1,1)). With e_t = y_t - level_{t-1}, SES gives
level_t = level_{t-1} + alpha e_t. ARIMA(0,1,1): y_t - y_{t-1} = e_t + theta e_{t-1},
whose one-step forecast is y_{t-1} + theta e_{t-1}. With theta = alpha - 1 this
equals level_{t-1}: y_{t-1} - (1 - alpha) e_{t-1} = level_{t-2} + alpha e_{t-1} ...
= level_{t-1}. The two sets of one-step forecasts coincide exactly.

Exercise 4 (expanding versus sliding window). On the CO2 data with horizon 12, step 12
and the same 22 forecast origins (month 240 onward), a sliding window of 120 months
against the expanding window: Holt-Winters mean MAE 0.456 (sliding) versus 0.406
(expanding); ARIMA(1,1,1)+seasonal difference 0.514 versus 0.517. More data helps
Holt-Winters, whose initial values and constants are estimated from the window, and
makes no difference to the ARIMA; with drifting dynamics the sliding window can win.

Exercise 5 (interval coverage). AR(1), phi = 0.7, n = 100, 300 simulated series,
95% intervals from ARIMA.forecast_se: empirical coverage 0.947 at h = 1 and 0.937 at
h = 6 (seed 0), close to the nominal 0.95 and a little below it on average, because
the intervals ignore the uncertainty in the estimated parameters.

Exercise 6 (leakage audit). Replace every value after the origin with noise and
recompute the features: honest features do not move, a leaked one does. The audit
tests behaviour, so it catches leaks hidden in helpers that reading one function
misses. It cannot catch a column whose past values were rewritten after the fact
(late-arriving corrections, "promotions that actually ran"): there the past itself is
wrong, and only an as-of snapshot of the data taken on the origin date reveals it.
"""
from __future__ import annotations

import numpy as np

from arima_scratch import ARIMA, simulate_arma
from forecast_scratch import (backtest, difference, fit_holt_winters, mae, mase, naive_forecast,
                              seasonal_naive_forecast, simple_exp_smoothing)

QUARTERLY_TRAIN = np.array([10, 12, 14, 11, 11, 13, 15, 12, 12, 14, 16, 13], dtype=float)
QUARTERLY_TEST = np.array([14, 15, 19, 14], dtype=float)


def baselines_by_hand() -> dict[str, float]:
    """Exercise 1: MAE and MASE of seasonal naive (m = 4) and naive (m = 1) on the toy series."""
    sn = seasonal_naive_forecast(QUARTERLY_TRAIN, 4, 4)
    nv = naive_forecast(QUARTERLY_TRAIN, 4)
    return {"seasonal_mae": mae(QUARTERLY_TEST, sn),
            "seasonal_mase": mase(QUARTERLY_TEST, sn, QUARTERLY_TRAIN, 4),
            "naive_mae": mae(QUARTERLY_TEST, nv),
            "naive_mase": mase(QUARTERLY_TEST, nv, QUARTERLY_TRAIN, 1)}


def ma1_rho1(theta: float) -> float:
    """Exercise 2: lag-1 autocorrelation of an MA(1) process."""
    return theta / (1.0 + theta ** 2)


def ses_vs_arima011(y: np.ndarray, alpha: float) -> float:
    """Exercise 3: largest gap between SES one-step forecasts (level0 = y[0]) and the
    one-step forecasts of an ARIMA(0,1,1) model with theta = alpha - 1."""
    y = np.asarray(y, dtype=float)
    fitted, _ = simple_exp_smoothing(y, alpha, level0=y[0])
    theta = alpha - 1.0
    pred = np.empty(len(y))
    pred[0] = y[0]
    err_prev = y[0] - pred[0]
    for t in range(1, len(y)):
        pred[t] = y[t - 1] + theta * err_prev
        err_prev = y[t] - pred[t]
    return float(np.abs(fitted - pred).max())


def sliding_origin_splits(n: int, window: int, horizon: int, step: int, first_origin: int | None = None):
    """Exercise 4: train on the `window` observations before each origin, test on the next `horizon`."""
    origin = window if first_origin is None else first_origin
    while origin + horizon <= n:
        yield np.arange(origin - window, origin), np.arange(origin, origin + horizon)
        origin += step


def sliding_backtest(y: np.ndarray, forecaster, window: int, horizon: int, step: int,
                     first_origin: int | None = None) -> np.ndarray:
    """Exercise 4: MAE per fold of a sliding-window backtest."""
    y = np.asarray(y, dtype=float)
    return np.array([mae(y[te], forecaster(y[tr], len(te)))
                     for tr, te in sliding_origin_splits(len(y), window, horizon, step, first_origin)])


def interval_coverage(n_sims: int = 300, n: int = 100, phi: float = 0.7, horizons=(1, 6),
                      seed: int = 0) -> dict[int, float]:
    """Exercise 5: share of future values inside the nominal 95% interval of an AR(1) forecast."""
    hits = {h: 0 for h in horizons}
    hmax = max(horizons)
    for i in range(n_sims):
        series = simulate_arma([phi], [], n + hmax, seed=seed * 100_000 + i)
        train, future = series[:n], series[n:]
        model = ARIMA(1, 0, 0).fit(train)
        fc, se = model.forecast(hmax), model.forecast_se(hmax)
        for h in horizons:
            hits[h] += int(abs(future[h - 1] - fc[h - 1]) <= 1.96 * se[h - 1])
    return {h: hits[h] / n_sims for h in horizons}


def future_invariant(panel, s: int, t: int, h: int, feature_fn, trials: int = 5, seed: int = 0) -> bool:
    """True if feature_fn(panel, s, t, h, history) ignores every value after day t."""
    rng = np.random.default_rng(seed)
    real = panel.sales[s]
    base = feature_fn(panel, s, t, h, real.copy())
    scale = np.nanmean(real[:t + 1])
    for _ in range(trials):
        noisy = real.copy()
        noisy[t + 1:] = rng.uniform(0, 3 * scale, real.shape[0] - t - 1)
        if not np.allclose(feature_fn(panel, s, t, h, noisy), base):
            return False
    return True
