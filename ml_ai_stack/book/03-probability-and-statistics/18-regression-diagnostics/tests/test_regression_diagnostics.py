import numpy as np
import statsmodels.api as sm
from statsmodels.graphics.regressionplots import plot_ccpr
from statsmodels.stats.outliers_influence import OLSInfluence
from statsmodels.stats.stattools import durbin_watson as sm_dw

from regression_diagnostics import (ar1_noise, cooks_cutoff, diagnostics, durbin_watson,
                                    hat_matrix, leave_one_out_cooks, partial_residuals,
                                    r_squared_of_fit, resid_qq_correlation)
from regression_diagnostics_solutions import dffits, flag_cases, loo_residuals


def make(seed=0, n=40):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = 3 + 2 * x + rng.normal(0, 1, n)
    return x, y


def planted():
    x, y = make()
    x = np.append(x, [5.0, 22.0, 25.0])
    y = np.append(y, [3 + 2 * 5.0 + 8.0, 3 + 2 * 22.0, 3 + 2 * 25.0 - 12.0])   # outlier, leverage, influential
    return sm.add_constant(x), y


def test_hat_matrix_properties():
    X, y = planted()
    H = hat_matrix(X)
    h = np.diag(H)
    assert np.allclose(H, H.T) and np.allclose(H @ H, H)
    assert abs(h.sum() - X.shape[1]) < 1e-10
    assert h.min() >= 1 / len(h) - 1e-12 and h.max() <= 1 + 1e-12
    assert np.allclose(H @ X, X)


def test_matches_statsmodels_influence():
    X, y = planted()
    d = diagnostics(X, y)
    infl = OLSInfluence(sm.OLS(y, X).fit())
    assert np.allclose(d.leverage, infl.hat_matrix_diag)
    assert np.allclose(d.standardized, infl.resid_studentized_internal)
    assert np.allclose(d.studentized, infl.resid_studentized_external)
    assert np.allclose(d.cooks, infl.cooks_distance[0])


def test_cooks_equals_leave_one_out_refits():
    X, y = planted()
    assert np.allclose(diagnostics(X, y).cooks, leave_one_out_cooks(X, y), atol=1e-10)


def test_planted_cases_are_flagged():
    X, y = planted()
    d = diagnostics(X, y)
    n = len(y)
    assert abs(d.studentized[40]) > 2.5 and d.leverage[40] < 2 * X.shape[1] / n
    assert d.leverage[41] > 2 * X.shape[1] / n
    assert d.cooks[42] > cooks_cutoff(n, X.shape[1]) and d.cooks[42] == d.cooks.max()
    assert set(flag_cases(d)["influential"]) >= {42}


def test_solution_helpers_agree_with_formulas():
    X, y = planted()
    d = diagnostics(X, y)
    assert np.allclose(dffits(d), d.studentized * np.sqrt(d.leverage / (1 - d.leverage)))
    loo = loo_residuals(X, y)
    assert np.allclose(loo, d.resid / (1 - d.leverage))


def test_durbin_watson_matches_statsmodels_and_ar1():
    rng = np.random.default_rng(0)
    e = rng.normal(size=500)
    assert np.isclose(durbin_watson(e), sm_dw(e))
    assert abs(durbin_watson(e) - 2.0) < 0.2
    ar = ar1_noise(2000, 0.7, seed=1)
    assert durbin_watson(ar) < 0.8
    r1 = np.corrcoef(ar[1:], ar[:-1])[0, 1]
    assert abs(durbin_watson(ar) - 2 * (1 - r1)) < 0.02


def test_partial_residuals_reveal_curvature_and_keep_the_slope():
    rng = np.random.default_rng(0)
    n = 400
    x1, x2 = rng.uniform(-2, 2, n), rng.normal(size=n)
    y = 1 + 1.0 * x1 + 1.5 * x1 ** 2 + 0.5 * x2 + rng.normal(0, 0.3, n)
    X = sm.add_constant(np.column_stack([x1, x2]))
    pr = partial_residuals(X, y, 1)
    gap = r_squared_of_fit(x1, pr, 2) - r_squared_of_fit(x1, pr, 1)
    assert gap > 0.2
    # correct model: slope of the partial residuals against x2 is exactly beta_2
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    pr2 = partial_residuals(X, y, 2)
    assert abs(np.polyfit(x2, pr2, 1)[0] - coef[2]) < 1e-8


def test_partial_residuals_match_statsmodels_ccpr():
    import matplotlib
    matplotlib.use("Agg")
    rng = np.random.default_rng(1)
    x1, x2 = rng.normal(size=100), rng.normal(size=100)
    y = 1 + x1 - x2 + rng.normal(0, 0.5, 100)
    X = sm.add_constant(np.column_stack([x1, x2]))
    res = sm.OLS(y, X).fit()
    fig = plot_ccpr(res, 1)
    pts = fig.axes[0].lines[0].get_xydata()
    assert np.allclose(np.sort(pts[:, 1]), np.sort(partial_residuals(X, y, 1)))
    assert np.allclose(np.sort(pts[:, 0]), np.sort(x1))


def test_qq_correlation_of_residuals():
    rng = np.random.default_rng(0)
    assert resid_qq_correlation(rng.normal(size=1000)) > 0.995
    assert resid_qq_correlation(rng.standard_t(2, size=1000)) < 0.95
