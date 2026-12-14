"""Time series forecasting from scratch: decomposition, autocorrelation, baselines,
exponential smoothing, autoregression, forecast metrics and rolling-origin backtests.

Series are 1-D NumPy arrays ordered in time, equally spaced, with no gaps.
"""
from __future__ import annotations

from typing import Callable, Iterator

import numpy as np


# ---------------------------------------------------------------- data

def load_co2_monthly():
    """Monthly mean CO2 at Mauna Loa (ppm), Jan 1960 to Dec 2001, as a pandas Series.

    The weekly flask data bundled with statsmodels (Keeling and Whorf) is averaged per
    calendar month; the few months with no measurement are filled by linear interpolation.
    """
    import statsmodels.api as sm

    weekly = sm.datasets.co2.load_pandas().data["co2"]
    monthly = weekly.resample("MS").mean().interpolate(method="linear")
    return monthly["1960-01-01":"2001-12-01"]


# ---------------------------------------------------------------- decomposition

def centered_moving_average(y: np.ndarray, period: int) -> np.ndarray:
    """Moving average centred on each point, NaN where the window does not fit.

    Odd period m: plain average of the m points around t.
    Even period m: the "2 x m" average, weights [1/2, 1, ..., 1, 1/2] / m over m + 1 points,
    so the window is centred on t and every season gets equal weight.
    """
    y = np.asarray(y, dtype=float)
    if period % 2:
        w = np.ones(period) / period
    else:
        w = np.r_[0.5, np.ones(period - 1), 0.5] / period
    half = len(w) // 2
    out = np.full(len(y), np.nan)
    out[half:len(y) - half] = np.convolve(y, w, mode="valid")
    return out


def classical_decompose(y: np.ndarray, period: int) -> dict[str, np.ndarray]:
    """Additive classical decomposition y = trend + seasonal + residual.

    trend: centred moving average. seasonal: for each position in the cycle, the mean of
    (y - trend) over all cycles, then shifted so the m seasonal values sum to zero.
    """
    y = np.asarray(y, dtype=float)
    trend = centered_moving_average(y, period)
    detrended = y - trend
    pos = np.arange(len(y)) % period
    idx = np.array([np.nanmean(detrended[pos == j]) for j in range(period)])
    idx -= idx.mean()
    seasonal = idx[pos]
    return {"trend": trend, "seasonal": seasonal, "resid": y - trend - seasonal, "indices": idx}


# ---------------------------------------------------------------- autocorrelation

def acf(y: np.ndarray, nlags: int) -> np.ndarray:
    """Sample autocorrelation r_0..r_nlags.

    r_k = sum_{t=k}^{n-1} (y_t - ybar)(y_{t-k} - ybar) / sum_t (y_t - ybar)^2
    """
    y = np.asarray(y, dtype=float)
    d = y - y.mean()
    denom = d @ d
    return np.array([d[k:] @ d[:len(d) - k] / denom for k in range(nlags + 1)])


def difference(y: np.ndarray, lag: int = 1) -> np.ndarray:
    """y_t - y_{t-lag}, which is `lag` points shorter than y."""
    y = np.asarray(y, dtype=float)
    return y[lag:] - y[:-lag]


# ---------------------------------------------------------------- baseline forecasts

def mean_forecast(y: np.ndarray, h: int) -> np.ndarray:
    return np.full(h, np.mean(y))


def naive_forecast(y: np.ndarray, h: int) -> np.ndarray:
    """Repeat the last observation."""
    return np.full(h, y[-1], dtype=float)


def seasonal_naive_forecast(y: np.ndarray, h: int, period: int) -> np.ndarray:
    """Repeat the last full season: y_hat_{n+j} = y_{n+j-period*(floor((j-1)/period)+1)}."""
    last = np.asarray(y, dtype=float)[-period:]
    return np.array([last[j % period] for j in range(h)])


def seasonal_naive_drift_forecast(y: np.ndarray, h: int, period: int) -> np.ndarray:
    """Seasonal naive plus the average year-on-year change: for a forecast k seasons ahead,
    add k times the mean of (y_t - y_{t-period}) over the training data."""
    y = np.asarray(y, dtype=float)
    yearly_change = np.mean(y[period:] - y[:-period])
    base = seasonal_naive_forecast(y, h, period)
    k = np.arange(h) // period + 1
    return base + k * yearly_change


def drift_forecast(y: np.ndarray, h: int) -> np.ndarray:
    """Straight line through the first and last observations, extended h steps."""
    slope = (y[-1] - y[0]) / (len(y) - 1)
    return y[-1] + slope * np.arange(1, h + 1)


# ---------------------------------------------------------------- exponential smoothing

def simple_exp_smoothing(y: np.ndarray, alpha: float, level0: float) -> tuple[np.ndarray, float]:
    """One-step-ahead fitted values and the final level.

    level_t = alpha * y_t + (1 - alpha) * level_{t-1}; the forecast of y_{t+1} is level_t.
    """
    level = level0
    fitted = np.empty(len(y))
    for t, yt in enumerate(y):
        fitted[t] = level
        level = alpha * yt + (1 - alpha) * level
    return fitted, level


def holt_winters_additive(y: np.ndarray, alpha: float, beta: float, gamma: float, period: int,
                          level0: float, trend0: float, season0: np.ndarray,
                          h: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Additive Holt-Winters. Returns (one-step-ahead fitted values, h-step forecasts).

        level_t  = alpha (y_t - s_{t-m}) + (1 - alpha)(level_{t-1} + trend_{t-1})
        trend_t  = beta (level_t - level_{t-1}) + (1 - beta) trend_{t-1}
        s_t      = gamma (y_t - level_{t-1} - trend_{t-1}) + (1 - gamma) s_{t-m}
        y_hat_{n+j} = level_n + j trend_n + s_{n+j-m(floor((j-1)/m)+1)}

    season0 holds the m initial seasonal values s_{1-m}, ..., s_0.
    """
    y = np.asarray(y, dtype=float)
    m = period
    season = list(np.asarray(season0, dtype=float))   # season[t] is s_{t+1-m} relative to the start
    level, trend = level0, trend0
    fitted = np.empty(len(y))
    for t, yt in enumerate(y):
        s_old = season[t]
        fitted[t] = level + trend + s_old
        new_level = alpha * (yt - s_old) + (1 - alpha) * (level + trend)
        new_trend = beta * (new_level - level) + (1 - beta) * trend
        season.append(gamma * (yt - level - trend) + (1 - gamma) * s_old)
        level, trend = new_level, new_trend
    last_season = season[-m:]
    forecast = np.array([level + (j + 1) * trend + last_season[j % m] for j in range(h)])
    return fitted, forecast


def holt_winters_initial(y: np.ndarray, period: int) -> tuple[float, float, np.ndarray]:
    """Simple starting values from the first two seasons.

    level0 = mean of season 1; trend0 = (mean of season 2 - mean of season 1) / m;
    season0 = deviations of season 1 from its mean.
    """
    y = np.asarray(y, dtype=float)
    m = period
    first, second = y[:m], y[m:2 * m]
    return float(first.mean()), float((second.mean() - first.mean()) / m), first - first.mean()


# ---------------------------------------------------------------- autoregression

def lag_matrix(y: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Design matrix [1, y_{t-1}, ..., y_{t-p}] and target y_t for t = p..n-1."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    X = np.column_stack([np.ones(n - p)] + [y[p - j:n - j] for j in range(1, p + 1)])
    return X, y[p:]


def fit_ar(y: np.ndarray, p: int) -> np.ndarray:
    """Least-squares AR(p) coefficients [c, phi_1, ..., phi_p] for y_t = c + sum phi_j y_{t-j} + e_t."""
    X, target = lag_matrix(y, p)
    coef, *_ = np.linalg.lstsq(X, target, rcond=None)
    return coef


def forecast_ar(y: np.ndarray, coef: np.ndarray, h: int) -> np.ndarray:
    """Recursive h-step forecast: each forecast is fed back in as a lagged value."""
    p = len(coef) - 1
    hist = list(np.asarray(y, dtype=float)[-p:]) if p else []
    out = []
    for _ in range(h):
        nxt = coef[0] + sum(coef[j] * hist[-j] for j in range(1, p + 1))
        out.append(nxt)
        hist.append(nxt)
    return np.array(out)


def undifference(last_values: np.ndarray, diffs: np.ndarray, lag: int = 1) -> np.ndarray:
    """Invert `difference`: rebuild levels from the last `lag` observed levels and forecast diffs."""
    hist = list(np.asarray(last_values, dtype=float)[-lag:])
    for d in diffs:
        hist.append(hist[-lag] + d)
    return np.array(hist[lag:])


# ---------------------------------------------------------------- metrics

def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def mape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Mean absolute percentage error, in percent. Undefined if any y is 0."""
    y = np.asarray(y, dtype=float)
    return float(100 * np.mean(np.abs((y - np.asarray(yhat)) / y)))


def mase(y: np.ndarray, yhat: np.ndarray, y_train: np.ndarray, period: int = 1) -> float:
    """Mean absolute scaled error (Hyndman and Koehler 2006).

    MAE of the forecast divided by the in-sample MAE of the (seasonal) naive forecast on the
    training data. Below 1: better than the naive method was in-sample.
    """
    scale = np.mean(np.abs(difference(y_train, period)))
    return mae(y, yhat) / float(scale)


# ---------------------------------------------------------------- backtesting

def rolling_origin_splits(n: int, initial: int, horizon: int, step: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits: train on [0, origin), test on [origin, origin + horizon).

    The first origin is `initial`; each later one moves forward by `step`. Every test window
    lies strictly after its training window, as it will in production.
    """
    origin = initial
    while origin + horizon <= n:
        yield np.arange(origin), np.arange(origin, origin + horizon)
        origin += step


def backtest(y: np.ndarray, forecaster: Callable[[np.ndarray, int], np.ndarray],
             initial: int, horizon: int, step: int,
             metric: Callable[[np.ndarray, np.ndarray], float] = mae) -> np.ndarray:
    """Score `forecaster(train, h)` on every rolling-origin split; returns one score per fold."""
    y = np.asarray(y, dtype=float)
    scores = []
    for tr, te in rolling_origin_splits(len(y), initial, horizon, step):
        scores.append(metric(y[te], forecaster(y[tr], len(te))))
    return np.array(scores)


# ---------------------------------------------------------------- fitting Holt-Winters

def fit_holt_winters(y: np.ndarray, period: int, h: int = 0):
    """Fit alpha, beta, gamma in [0, 1] by minimizing the one-step squared error (Nelder-Mead on
    a logistic reparametrization) with `holt_winters_initial` starting values.

    Returns (params dict, fitted values, h-step forecast).
    """
    from scipy.optimize import minimize

    y = np.asarray(y, dtype=float)
    l0, b0, s0 = holt_winters_initial(y, period)

    def sse(z):
        a, b, g = 1 / (1 + np.exp(-np.asarray(z)))
        fitted, _ = holt_winters_additive(y, a, b, g, period, l0, b0, s0)
        return float(np.sum((y - fitted) ** 2))

    res = minimize(sse, x0=np.array([-1.0, -3.0, -1.0]), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 400})
    a, b, g = 1 / (1 + np.exp(-res.x))
    fitted, fc = holt_winters_additive(y, a, b, g, period, l0, b0, s0, h=h)
    return {"alpha": float(a), "beta": float(b), "gamma": float(g)}, fitted, fc


def holt_winters_forecaster(period: int):
    """A `forecaster(train, h)` function for `backtest`."""
    return lambda train, h: fit_holt_winters(train, period, h)[2]


# ---------------------------------------------------------------- seasonal ARIMA with statsmodels

def sarimax_forecaster(order: tuple[int, int, int], seasonal_order: tuple[int, int, int, int]):
    """A `forecaster(train, h)` function for `backtest`: refit statsmodels SARIMAX on every fold."""
    def forecast(train: np.ndarray, h: int) -> np.ndarray:
        import warnings

        from statsmodels.tsa.statespace.sarimax import SARIMAX

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = SARIMAX(np.asarray(train, float), order=order, seasonal_order=seasonal_order).fit(disp=False)
        return np.asarray(fit.forecast(h))

    return forecast


def aic_search(y: np.ndarray, orders, seasonal_orders) -> list[tuple[float, tuple, tuple]]:
    """Fit SARIMAX for every (order, seasonal order) pair; return (AIC, order, seasonal order), best first."""
    import warnings

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for o in orders:
            for so in seasonal_orders:
                out.append((float(SARIMAX(np.asarray(y, float), order=o, seasonal_order=so).fit(disp=False).aic), o, so))
    return sorted(out)


def make_daily_sales(n: int = 420, seed: int = 0) -> np.ndarray:
    """A daily series with a weekly pattern: slow upward trend, a fixed weekday profile, AR(1) noise."""
    rng = np.random.default_rng(seed)
    profile = np.array([0.0, 2.0, 3.0, 3.5, 5.0, 9.0, 7.0])           # Monday ... Sunday
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.6 * noise[t - 1] + rng.normal(0, 1.0)
    return 100 + 0.05 * np.arange(n) + profile[np.arange(n) % 7] + noise
