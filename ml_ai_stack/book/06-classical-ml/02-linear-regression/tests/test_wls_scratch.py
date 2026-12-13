import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

from wls_scratch import expand_by_frequency, fit_wls, fit_wls_rowscale


def data(seed=0, n=80):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, (n, 2))
    X = np.column_stack([np.ones(n), x])
    y = X @ np.array([1.0, 2.0, -1.0]) + rng.normal(0, 1, n)
    return X, y, rng.uniform(0.2, 3.0, n)


def test_scratch_sklearn_statsmodels_agree():
    X, y, w = data()
    b = fit_wls(X, y, w)
    sk = LinearRegression().fit(X[:, 1:], y, sample_weight=w)
    assert np.allclose(b, np.r_[sk.intercept_, sk.coef_])
    assert np.allclose(b, sm.WLS(y, X, weights=w).fit().params)


def test_rowscale_equals_normal_equations():
    X, y, w = data(1)
    assert np.allclose(fit_wls(X, y, w), fit_wls_rowscale(X, y, w))


def test_unit_weights_are_ols():
    X, y, _ = data(2)
    assert np.allclose(fit_wls(X, y, np.ones(len(y))), np.linalg.lstsq(X, y, rcond=None)[0])


def test_frequency_weights_equal_duplicated_rows():
    X, y, _ = data(3, 30)
    counts = np.random.default_rng(0).integers(1, 6, 30)
    Xd, yd = expand_by_frequency(X, y, counts)
    assert np.allclose(fit_wls(X, y, counts), np.linalg.lstsq(Xd, yd, rcond=None)[0])


def test_weights_scale_invariant():
    X, y, w = data(4)
    assert np.allclose(fit_wls(X, y, w), fit_wls(X, y, 7.5 * w))


def test_inverse_variance_weights_beat_ols_under_heteroscedasticity():
    rng = np.random.default_rng(0)
    n = 60
    x = rng.uniform(1, 10, n)
    X = np.column_stack([np.ones(n), x])
    sd = 0.3 * x ** 1.5
    ols_s, wls_s = [], []
    for _ in range(1500):
        y = 1 + 2 * x + rng.normal(0, 1, n) * sd
        ols_s.append(np.linalg.lstsq(X, y, rcond=None)[0][1])
        wls_s.append(fit_wls(X, y, 1 / sd ** 2)[1])
    assert np.var(wls_s) < 0.8 * np.var(ols_s)
    assert abs(np.mean(wls_s) - 2) < 0.02
