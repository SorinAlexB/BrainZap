"""Reference solutions for the chapter 3.12 exercises.

Exercise 1 (derivation). With X = [1, x], X'X = [[n, sum x], [sum x, sum x^2]].
Its inverse has (2, 2) entry n / (n sum x^2 - (sum x)^2) = 1 / sum (x - x_bar)^2,
because n sum x^2 - (sum x)^2 = n sum (x - x_bar)^2. So var(slope) = sigma^2 / sum (x - x_bar)^2.

Exercise 2 (reading a table). (a) Holding the other nine measurements fixed, one
more unit of BMI is associated with about 5.6 more units of progression, 95% CI
roughly 4.2 to 7.0. (b) No: age's large p-value means its coefficient cannot be
distinguished from 0 *given the other features*; age may still be associated
with progression on its own (it is correlated with bp and the serum measures).
(c) Collinearity: s1 and s2 have VIFs of about 59 and 39, so their standard
errors are inflated about sqrt(59) = 7.7 and sqrt(39) = 6.3 times.

Exercise 4. On the diabetes data the joint test that s1 = s2 = s3 = s4 = 0 gives
F = 6.55 on (4, 431) degrees of freedom, p = 4.0e-5: the cholesterol
block matters jointly although no single one of s1-s4 is significant at 5%.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from regression_inference import ols


def slope_se_simple(x, y) -> float:
    """Standard error of the slope in y = a + b x: sigma_hat / sqrt(sum (x - x_bar)^2)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    sxx = ((x - x.mean()) ** 2).sum()
    b = ((x - x.mean()) * (y - y.mean())).sum() / sxx
    a = y.mean() - b * x.mean()
    sigma2 = ((y - a - b * x) ** 2).sum() / (x.size - 2)
    return float(np.sqrt(sigma2 / sxx))


def hc3_se(X, y) -> np.ndarray:
    """HC3 sandwich standard errors: residuals scaled by 1 / (1 - h_ii), h the leverages."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    bread = np.linalg.inv(X.T @ X)
    e = y - X @ (bread @ X.T @ y)
    h = np.einsum("ij,jk,ik->i", X, bread, X)
    meat = X.T @ (X * ((e / (1 - h)) ** 2)[:, None])
    return np.sqrt(np.diag(bread @ meat @ bread))


def nested_f_test(X_full, X_reduced, y) -> tuple[float, int, int, float]:
    """F-test that the extra columns of X_full (beyond X_reduced) all have coefficient 0.

    Returns (F, df_num, df_den, p).
    """
    full, red = ols(X_full, y), ols(X_reduced, y)
    rss_f = float(full.resid @ full.resid)
    rss_r = float(red.resid @ red.resid)
    q = np.asarray(X_full).shape[1] - np.asarray(X_reduced).shape[1]
    F = ((rss_r - rss_f) / q) / (rss_f / full.df_resid)
    return float(F), int(q), int(full.df_resid), float(stats.f.sf(F, q, full.df_resid))


def pairs_bootstrap_se(X, y, n_boot: int = 2_000, seed: int = 0) -> np.ndarray:
    """Standard errors from resampling whole rows (x_i, y_i) with replacement."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    coefs = np.empty((n_boot, X.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        coefs[b] = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
    return coefs.std(axis=0, ddof=1)
