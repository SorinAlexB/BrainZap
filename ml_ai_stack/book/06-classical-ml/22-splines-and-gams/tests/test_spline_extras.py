import numpy as np
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess

from spline_basis import OrthoPoly, fit_ols, predict_ols
from spline_extras import (anova_f, cubic_spline_cv_mse, lambda_for_df, loess, loess_cv_mse, loocv_brute,
                           loocv_shortcut, logistic_prob_band, ols_mean_band, semiparametric_fit, smoother_matrix,
                           smoothing_df, step_basis, step_cv_mse, step_edges)


def sine(n=100, seed=0, sd=0.3, hi=10.0):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, hi, n))
    return x, np.sin(x) + rng.normal(0, sd, n)


# ------------------------------------------------------------------ pointwise bands
def test_ols_band_matches_statsmodels_get_prediction():
    x, y = sine(60)
    op = OrthoPoly(4).fit(x)
    X = np.column_stack([np.ones(60), op.transform(x)])
    grid = np.linspace(0, 10, 50)
    X0 = np.column_stack([np.ones(50), op.transform(grid)])
    fit, lo, hi = ols_mean_band(X, y, X0)
    ci = sm.OLS(y, X).fit().get_prediction(X0).conf_int(alpha=0.05)
    assert np.allclose(lo, ci[:, 0]) and np.allclose(hi, ci[:, 1])
    assert np.all(lo < fit) and np.all(fit < hi)


def test_logistic_band_stays_in_unit_interval_and_matches_statsmodels_covariance():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 10, 200)
    y = (rng.random(200) < 1 / (1 + np.exp(-2.5 * np.sin(x)))).astype(float)
    op = OrthoPoly(5).fit(x)
    X = np.column_stack([np.ones(200), op.transform(x)])
    grid = np.linspace(0, 10, 100)
    X0 = np.column_stack([np.ones(100), op.transform(grid)])
    p, lo, hi = logistic_prob_band(X, y, X0)
    assert lo.min() > 0 and hi.max() < 1 and np.all(lo < p) and np.all(p < hi)
    g = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    eta, se = X0 @ g.params, np.sqrt(np.einsum("ij,jk,ik->i", X0, g.cov_params(), X0))
    sig = lambda v: 1 / (1 + np.exp(-v))
    assert np.allclose(lo, sig(eta - 2 * se), atol=1e-4) and np.allclose(hi, sig(eta + 2 * se), atol=1e-4)


# ------------------------------------------------------------------ step functions
def test_step_fit_equals_bin_means():
    x, y = sine(300, 1)
    edges = step_edges(x, 6)
    B = step_basis(x, edges)
    assert B.shape == (300, 5)
    fit = predict_ols(fit_ols(B, y), B)
    b = np.searchsorted(edges, x, side="right")
    means = np.array([y[b == k].mean() for k in range(6)])
    assert np.allclose(fit, means[b])


def test_cubic_spline_beats_step_function_with_the_same_number_of_parameters():
    x, y = sine(300, 1, hi=10.0)
    for n_params in (6, 8, 12):
        assert cubic_spline_cv_mse(x, y, n_params) < step_cv_mse(x, y, n_params)


# ------------------------------------------------------------------ smoothing splines
def test_loocv_shortcut_matches_brute_force():
    x, y = sine(60, 2)
    for lam in (0.01, 0.3, 10.0):
        S = smoother_matrix(x, lam)
        assert np.isclose(loocv_shortcut(S, y), loocv_brute(x, y, lam), rtol=1e-6)


def test_df_decreases_with_lambda_towards_two():
    x, _ = sine(60, 2)
    dfs = [smoothing_df(x, lam) for lam in (1e-4, 1e-2, 1, 1e2, 1e4, 1e7)]
    assert all(a > b for a, b in zip(dfs, dfs[1:]))
    assert dfs[-1] < 2.001 and dfs[0] > 30


def test_smoother_reproduces_linear_functions_and_is_symmetric():
    x, _ = sine(50, 3)
    S = smoother_matrix(x, 0.5)
    line = 3 * x - 2
    assert np.allclose(S @ line, line, atol=1e-8)
    assert np.allclose(S, S.T, atol=1e-10)
    assert np.allclose(S @ np.ones(50), 1, atol=1e-8)


def test_lambda_for_df_hits_the_target():
    x, _ = sine(50, 4)
    lam = lambda_for_df(x, 6.0)
    assert abs(smoothing_df(x, lam) - 6.0) < 1e-3


# ------------------------------------------------------------------ additive-model ANOVA
def _anova_data(nonlinear: bool, seed: int, n=300):
    r = np.random.default_rng(seed)
    X = np.column_stack([r.uniform(0, 10, n), r.uniform(-1, 1, n)])
    f1 = np.sin(X[:, 0]) if nonlinear else 0.3 * X[:, 0]
    return X, 1 + f1 + 0.8 * X[:, 1] + r.normal(0, 0.4, n)


def test_anova_detects_nonlinearity_and_not_a_linear_truth():
    X, y = _anova_data(True, 5)
    lin = semiparametric_fit(X, y, smooth=[], linear=[0, 1])
    smo = semiparametric_fit(X, y, smooth=[0], linear=[1])
    assert anova_f(lin, smo)[3] < 1e-6
    X, y = _anova_data(False, 5)
    lin = semiparametric_fit(X, y, smooth=[], linear=[0, 1])
    smo = semiparametric_fit(X, y, smooth=[0], linear=[1])
    assert anova_f(lin, smo)[3] > 0.001            # one data set; the calibration test below checks the rate


def test_anova_rejection_rate_under_a_linear_truth_is_near_nominal():
    ps = []
    for s in range(120):
        X, y = _anova_data(False, 100 + s, n=150)
        ps.append(anova_f(semiparametric_fit(X, y, smooth=[], linear=[0, 1]),
                          semiparametric_fit(X, y, smooth=[0], linear=[1]))[3])
    assert 0.01 < np.mean(np.array(ps) < 0.05) < 0.13


def test_semiparametric_edf_counts_parameters_for_linear_models():
    X, y = _anova_data(True, 1)
    m = semiparametric_fit(X, y, smooth=[], linear=[0, 1])
    assert np.isclose(m["edf"], 3.0) and np.isclose(m["df_resid"], 297)


# ------------------------------------------------------------------ local regression
def test_loess_matches_statsmodels_lowess_at_the_data_points():
    x, y = sine(100, 0)
    for frac in (0.2, 0.5, 0.8):
        assert np.allclose(loess(x, y, frac, 1), lowess(y, x, frac=frac, it=0, return_sorted=False), atol=1e-8)


def test_local_linear_reproduces_a_line_and_local_constant_does_not():
    x = np.sort(np.random.default_rng(1).uniform(0, 10, 80))
    y = 2 * x + 1
    assert np.allclose(loess(x, y, 0.3, 1), y, atol=1e-9)
    assert np.abs(loess(x, y, 0.3, 0) - y).max() > 0.5


def test_cv_chosen_span_is_interior_to_the_grid():
    x, y = sine(120, 2)
    grid = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]
    cv = [loess_cv_mse(x, y, f) for f in grid]
    assert 0 < int(np.argmin(cv)) < len(grid) - 1
