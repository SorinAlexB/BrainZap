"""Stationarity, PACF, Yule-Walker, an ADF statistic and ARIMA (conditional least squares),
built on the helpers in forecast_scratch.py."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from forecast_scratch import acf, difference, undifference


# ------------------------------------------------------------------ simulation

def simulate_arma(phi, theta, n: int, sigma: float = 1.0, mu: float = 0.0, seed: int = 0,
                  burn: int = 300) -> np.ndarray:
    """y_t - mu = sum phi_i (y_{t-i} - mu) + e_t + sum theta_j e_{t-j}, e_t ~ N(0, sigma^2)."""
    phi, theta = np.atleast_1d(phi).astype(float), np.atleast_1d(theta).astype(float)
    rng = np.random.default_rng(seed)
    total = n + burn
    e = rng.normal(0.0, sigma, total)
    w = np.zeros(total)
    p, q = len(phi), len(theta)
    for t in range(total):
        ar = sum(phi[i] * w[t - 1 - i] for i in range(p) if t - 1 - i >= 0)
        ma = sum(theta[j] * e[t - 1 - j] for j in range(q) if t - 1 - j >= 0)
        w[t] = ar + e[t] + ma
    return w[burn:] + mu


def random_walk(n: int, drift: float = 0.0, seed: int = 0) -> np.ndarray:
    """y_t = y_{t-1} + drift + e_t with y_0 = 0 and standard normal shocks."""
    rng = np.random.default_rng(seed)
    return np.cumsum(drift + rng.normal(size=n))


# ------------------------------------------------------------- PACF, Yule-Walker

def pacf_durbin_levinson(y: np.ndarray, nlags: int) -> np.ndarray:
    """Partial autocorrelations phi_11, ..., phi_nlags,nlags from the sample ACF.

    Durbin-Levinson: phi_kk = (r_k - sum_j phi_{k-1,j} r_{k-j}) / (1 - sum_j phi_{k-1,j} r_j),
    phi_kj = phi_{k-1,j} - phi_kk phi_{k-1,k-j}. Returns an array with phi_00 = 1 first.
    """
    r = acf(y, nlags)
    out = np.ones(nlags + 1)
    prev = np.zeros(0)
    for k in range(1, nlags + 1):
        num = r[k] - (prev @ r[k - 1:0:-1] if k > 1 else 0.0)
        den = 1.0 - (prev @ r[1:k] if k > 1 else 0.0)
        phi_kk = num / den
        prev = np.r_[prev - phi_kk * prev[::-1], phi_kk] if k > 1 else np.array([phi_kk])
        out[k] = phi_kk
    return out


def yule_walker(y: np.ndarray, p: int) -> tuple[np.ndarray, float]:
    """AR(p) coefficients from the Yule-Walker equations R phi = r with the sample ACF
    (divisor n). Returns (phi_1..phi_p, innovation variance estimate)."""
    y = np.asarray(y, dtype=float)
    r = acf(y, p)
    R = np.array([[r[abs(i - j)] for j in range(p)] for i in range(p)])
    phi = np.linalg.solve(R, r[1:p + 1])
    sigma2 = y.var() * (1.0 - phi @ r[1:p + 1])
    return phi, float(sigma2)


# --------------------------------------------------------------------- ADF

def adf_statistic(y: np.ndarray, lags: int = 0) -> float:
    """Augmented Dickey-Fuller t-statistic (regression with a constant, no trend).

    Regress  dy_t = a + g y_{t-1} + sum_{i=1..lags} d_i dy_{t-i} + e_t  by least squares
    and return the t-statistic of g. Under the unit-root null it follows the
    Dickey-Fuller distribution, not Student's t: compare it with its critical values
    (about -2.86 at the 5% level for large samples).
    """
    y = np.asarray(y, dtype=float)
    dy = np.diff(y)
    n = len(dy)
    target = dy[lags:]
    cols = [np.ones(n - lags), y[lags:-1]]
    cols += [dy[lags - i:n - i] for i in range(1, lags + 1)]
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ beta
    s2 = resid @ resid / (len(target) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(beta[1] / np.sqrt(cov[1, 1]))


# --------------------------------------------------------------------- ARMA by CSS

def arma_residuals(w: np.ndarray, mu: float, phi: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Conditional residuals of an ARMA(p, q) model for the series w.

    e_t = (w_t - mu) - sum phi_i (w_{t-i} - mu) - sum theta_j e_{t-j}, with e_t = 0 for the
    first max(p, ...) = p steps, which are used only as starting values (conditioning).
    """
    w = np.asarray(w, dtype=float) - mu
    p, q = len(phi), len(theta)
    e = np.zeros(len(w))
    for t in range(p, len(w)):
        ar = sum(phi[i] * w[t - 1 - i] for i in range(p))
        ma = sum(theta[j] * e[t - 1 - j] for j in range(q) if t - 1 - j >= p)
        e[t] = w[t] - ar - ma
    return e


def fit_arma_css(w: np.ndarray, p: int, q: int, include_mean: bool = True) -> dict:
    """Conditional-sum-of-squares ARMA(p, q) fit by BFGS.

    Minimizes sum_{t>=p} e_t^2 over (mu, phi, theta). Starting values: least-squares AR(p).
    Returns a dict with mu, phi, theta, sigma2 and the residuals.
    """
    w = np.asarray(w, dtype=float)
    n_par = int(include_mean) + p + q

    def unpack(par):
        mu = par[0] if include_mean else 0.0
        k = int(include_mean)
        return mu, par[k:k + p], par[k + p:k + p + q]

    def sse(par):
        mu, phi, theta = unpack(par)
        with np.errstate(over="ignore", invalid="ignore"):   # BFGS may probe explosive models
            e = arma_residuals(w, mu, phi, theta)[p:]
            val = e @ e
        return val if np.isfinite(val) else 1e12

    if n_par == 0:                                      # white noise with a known mean of zero
        return {"mu": 0.0, "phi": np.zeros(0), "theta": np.zeros(0), "sigma2": float(w @ w / len(w)), "resid": w.copy()}
    x0 = np.zeros(n_par)
    if include_mean:
        x0[0] = w.mean()
    if p > 0:
        d = w - w.mean()
        X = np.column_stack([d[p - j:len(d) - j] for j in range(1, p + 1)])
        x0[int(include_mean):int(include_mean) + p] = np.linalg.lstsq(X, d[p:], rcond=None)[0]
    res = minimize(sse, x0, method="BFGS")
    mu, phi, theta = unpack(res.x)
    e = arma_residuals(w, mu, phi, theta)[p:]
    return {"mu": float(mu), "phi": np.array(phi), "theta": np.array(theta),
            "sigma2": float(e @ e / len(e)), "resid": e}


def forecast_arma(w: np.ndarray, mu: float, phi: np.ndarray, theta: np.ndarray, h: int) -> np.ndarray:
    """h-step forecast of an ARMA process: future shocks are replaced by their mean, zero,
    and past shocks by the model's residuals."""
    w = np.asarray(w, dtype=float)
    p, q = len(phi), len(theta)
    e_hist = list(arma_residuals(w, mu, phi, theta))
    x = list(w - mu)
    out = []
    for _ in range(h):
        ar = sum(phi[i] * x[-1 - i] for i in range(p)) if p else 0.0
        ma = sum(theta[j] * e_hist[-1 - j] for j in range(q)) if q else 0.0
        nxt = ar + ma
        out.append(nxt + mu)
        x.append(nxt)
        e_hist.append(0.0)
    return np.array(out)


def psi_weights(ar_coefs: np.ndarray, theta: np.ndarray, h: int) -> np.ndarray:
    """MA(infinity) weights psi_0..psi_{h-1} of y_t = sum a_i y_{t-i} + e_t + sum theta_j e_{t-j}:
    psi_0 = 1, psi_j = theta_j + sum_{i=1..min(j,len(a))} a_i psi_{j-i}. The variance of the
    h-step forecast error is sigma^2 * sum_{j<h} psi_j^2."""
    a, theta = np.asarray(ar_coefs, float), np.asarray(theta, float)
    psi = np.zeros(h)
    psi[0] = 1.0
    for j in range(1, h):
        psi[j] = (theta[j - 1] if j - 1 < len(theta) else 0.0)
        psi[j] += sum(a[i - 1] * psi[j - i] for i in range(1, min(j, len(a)) + 1))
    return psi


def _poly_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.convolve(a, b)


class ARIMA:
    """ARIMA(p, d, q) with an optional seasonal difference, fitted by conditional least squares.

    The series is differenced d times at lag 1 and `seasonal_d` times at lag `period`;
    an ARMA(p, q) model (with a mean only if nothing was differenced) is fitted to the
    result, forecasts are made on that scale and summed back up.
    """

    def __init__(self, p: int, d: int, q: int, seasonal_d: int = 0, period: int = 12):
        self.p, self.d, self.q, self.seasonal_d, self.period = p, d, q, seasonal_d, period

    def _lags(self) -> list[int]:
        return [1] * self.d + [self.period] * self.seasonal_d

    def fit(self, y: np.ndarray) -> "ARIMA":
        y = np.asarray(y, dtype=float)
        self.y_ = y
        self.stages_ = [y]
        for lag in self._lags():
            self.stages_.append(difference(self.stages_[-1], lag))
        w = self.stages_[-1]
        self.arma_ = fit_arma_css(w, self.p, self.q, include_mean=not self._lags())
        self.sigma2_ = self.arma_["sigma2"]
        return self

    def forecast(self, h: int) -> np.ndarray:
        a = self.arma_
        fc = forecast_arma(self.stages_[-1], a["mu"], a["phi"], a["theta"], h)
        for k in range(len(self._lags()), 0, -1):
            lag = self._lags()[k - 1]
            fc = undifference(self.stages_[k - 1], fc, lag)
        return fc

    def forecast_se(self, h: int) -> np.ndarray:
        """Standard errors of the h-step forecasts (Gaussian errors, parameters taken as known)."""
        ar_poly = np.r_[1.0, -self.arma_["phi"]]
        for lag in self._lags():
            diff_poly = np.zeros(lag + 1)
            diff_poly[0], diff_poly[-1] = 1.0, -1.0
            ar_poly = _poly_mul(ar_poly, diff_poly)
        psi = psi_weights(-ar_poly[1:], self.arma_["theta"], h)
        return np.sqrt(self.sigma2_ * np.cumsum(psi ** 2))


def arima_forecaster(p: int, d: int, q: int, seasonal_d: int = 0, period: int = 12):
    """A `forecaster(train, h)` function for `backtest`."""
    return lambda train, h: ARIMA(p, d, q, seasonal_d, period).fit(train).forecast(h)
