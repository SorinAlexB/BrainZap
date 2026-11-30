import numpy as np
import statsmodels.api as sm
from scipy.interpolate import BSpline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold
from sklearn.preprocessing import SplineTransformer
from statsmodels.gam.api import BSplines, GLMGam

from gam_scratch import GAM, PSplineTerm, backfit, choose_lambda_gcv
from spline_basis import (OrthoPoly, bspline_basis, bspline_knot_vector, cubic_spline_cv_curve, fit_ols,
                          natural_cubic_basis, poly_basis, predict_ols, quantile_knots, truncated_power_basis)
from splines_gams_solutions import (backfit_iterations, edge_error, hinge_basis, poisson_pspline,
                                    press_choose_degree)


def sine(n=200, seed=0, sd=0.3):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 10, n))
    return x, np.sin(x) + rng.normal(0, sd, n)


def additive(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, (n, 3))
    truth = [np.sin(1.5 * X[:, 0]), 0.5 * X[:, 1] ** 2, np.zeros(n)]
    y = 2 + truth[0] + truth[1] + rng.normal(0, 0.3, n)
    return X, y, truth


# ------------------------------------------------------------------ Part A
def test_orthogonal_polynomials_are_orthonormal_and_span_the_same_fit():
    x = np.linspace(0, 100, 80)
    op = OrthoPoly(5).fit(x)
    Q = op.transform(x)
    assert np.allclose(Q.T @ Q, np.eye(5), atol=1e-10)
    assert abs(Q.sum(axis=0)).max() < 1e-8
    y = np.sin(x / 15)
    raw = predict_ols(fit_ols(poly_basis((x - 50) / 30, 5), y), poly_basis((x - 50) / 30, 5))
    assert np.allclose(raw, predict_ols(fit_ols(Q, y), Q), atol=1e-6)


def test_raw_polynomial_design_is_ill_conditioned():
    x = np.linspace(0, 1000, 50)
    raw = np.column_stack([np.ones(50), poly_basis(x, 6)])
    ortho = np.column_stack([np.ones(50), OrthoPoly(6).fit(x).transform(x)])
    assert np.linalg.cond(raw) > 1e6 * np.linalg.cond(ortho)


def test_cubic_truncated_spline_continuous_through_second_derivative():
    x, y = sine()
    knots = np.array([2.5, 5.0, 7.5])
    beta = fit_ols(truncated_power_basis(x, knots), y)
    f = lambda z: predict_ols(beta, truncated_power_basis(np.atleast_1d(z), knots))[0]
    for k in knots:
        h = 1e-3
        assert abs(f(k + 1e-9) - f(k - 1e-9)) < 1e-6
        d1 = lambda a: (f(a + h) - f(a - h)) / (2 * h)
        assert abs(d1(k + 2 * h) - d1(k - 2 * h)) < 0.05           # slope is continuous (no kink)
        d2 = lambda a: (f(a + h) - 2 * f(a) + f(a - h)) / h ** 2
        assert abs(d2(k + 2 * h) - d2(k - 2 * h)) < 0.5            # curvature continuous; third derivative jumps


def test_degree_zero_truncated_term_is_a_jump():
    col = lambda z: truncated_power_basis(np.atleast_1d(z), [5.0], degree=0)[0, -1]
    assert col(5.0 + 1e-9) - col(5.0 - 1e-9) == 1.0


def test_truncated_power_and_bspline_fits_agree():
    x, y = sine()
    interior = quantile_knots(x, 4)
    fit_t = predict_ols(fit_ols(truncated_power_basis(x, interior), y), truncated_power_basis(x, interior))
    t = bspline_knot_vector(x.min(), x.max(), interior)
    B = bspline_basis(x, t)
    fit_b = B @ np.linalg.lstsq(B, y, rcond=None)[0]
    assert np.allclose(fit_t, fit_b, atol=1e-6)


def test_bspline_matches_scipy_and_is_a_partition_of_unity():
    x = np.linspace(0, 10, 150)
    t = bspline_knot_vector(0, 10, [2, 5, 7])
    B = bspline_basis(x, t)
    assert np.allclose(B, BSpline.design_matrix(x, t, 3).toarray(), atol=1e-12)
    assert np.allclose(B.sum(axis=1), 1) and B.min() >= 0


def test_sklearn_spline_transformer_fit_is_close():
    # sklearn extends the knot vector instead of repeating the end knots, so the bases differ slightly
    x, y = sine()
    interior = np.array([2.5, 5.0, 7.5])
    t = bspline_knot_vector(x.min(), x.max(), interior)
    ours = bspline_basis(x, t)
    st = SplineTransformer(degree=3, knots=np.r_[x.min(), interior, x.max()][:, None])
    sk = st.fit_transform(x[:, None])
    assert sk.shape == ours.shape
    fit = lambda B: B @ np.linalg.lstsq(B, y, rcond=None)[0]
    assert np.sqrt(np.mean((fit(ours) - fit(sk)) ** 2)) < 0.05


def test_natural_spline_is_linear_beyond_the_boundary_knots():
    x, y = sine()
    knots = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    beta = fit_ols(natural_cubic_basis(x, knots), y)
    far = np.array([10.0, 12.0, 14.0, 16.0])
    f = predict_ols(beta, natural_cubic_basis(far, knots))
    assert np.allclose(np.diff(f, 2), 0, atol=1e-9)
    assert natural_cubic_basis(x, knots).shape[1] == len(knots) - 1


def test_natural_spline_has_smaller_boundary_variance_than_cubic():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 10, 100))
    knots = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    Bn = np.column_stack([np.ones(100), natural_cubic_basis(x, knots)])
    Bc = np.column_stack([np.ones(100), truncated_power_basis(x, knots[1:-1])])
    var_at = lambda B, z, Z: float(Z @ np.linalg.solve(B.T @ B, Z))
    zn = np.r_[1.0, natural_cubic_basis(np.array([0.0]), knots)[0]]
    zc = np.r_[1.0, truncated_power_basis(np.array([0.0]), knots[1:-1])[0]]
    assert var_at(Bn, 0, zn) < var_at(Bc, 0, zc)


def test_cv_picks_a_moderate_number_of_knots_on_a_sine():
    x, y = sine(300, 1)
    curve = cubic_spline_cv_curve(x, y, [0, 1, 2, 3, 5, 8, 15, 30])
    best = min(curve, key=curve.get)
    assert 2 <= best <= 15
    assert curve[0] > 2 * curve[best]


def test_degree_20_polynomial_misbehaves_between_the_points():
    assert edge_error(20) > 10 * edge_error(10) and edge_error(10) < edge_error(2)


def test_hinge_basis_equals_degree_one_bspline_fit():
    x, y = sine()
    interior = np.array([3.0, 6.0])
    fit_h = predict_ols(fit_ols(hinge_basis(x, interior), y), hinge_basis(x, interior))
    t = bspline_knot_vector(x.min(), x.max(), interior, degree=1)
    B = bspline_basis(x, t, degree=1)
    assert np.allclose(fit_h, B @ np.linalg.lstsq(B, y, rcond=None)[0], atol=1e-8)


def test_press_selects_a_modest_degree_for_cubic_truth():
    rng = np.random.default_rng(3)
    x = rng.uniform(-2, 2, 120)
    y = 1 + x - 0.8 * x ** 3 + rng.normal(0, 0.5, 120)
    d, scores = press_choose_degree(x, y, 8)
    assert d in (3, 4, 5)
    assert scores[1] > 2 * scores[d]


# ------------------------------------------------------------------ Part B
def test_backfitting_recovers_planted_additive_functions():
    X, y, truth = additive()
    b0, f, _ = backfit(X, y, 10, 0.1)
    for j in range(3):
        t = truth[j] - truth[j].mean()
        assert np.sqrt(np.mean((f[j] - t) ** 2)) < 0.1
    assert abs(b0 - (2 + truth[1].mean())) < 0.1


def test_backfitting_equals_the_joint_penalized_solution():
    X, y, _ = additive(300, 1)
    b0, f, it = backfit(X, y, 10, 0.5)
    m = GAM(10, 0.5).fit(X, y)
    assert np.allclose(b0 + sum(f), m.predict(X), atol=1e-7)
    assert it < 100


def test_gcv_picks_a_moderate_penalty():
    X, y, _ = additive()
    lam, scores = choose_lambda_gcv(X, y, [1e-2, 0.1, 1, 10, 1e3, 1e5])
    assert 1e-2 <= lam <= 10
    assert max(scores[-1], scores[0]) > 1.5 * min(scores)


def test_effective_df_falls_as_penalty_grows():
    X, y, _ = additive()
    edf = [GAM(10, lam).fit(X, y).hat_trace_ for lam in (0.01, 1, 100, 1e4)]
    assert all(a > b for a, b in zip(edf, edf[1:]))
    assert edf[-1] < 5


def test_gam_agrees_with_statsmodels_glmgam():
    X, y, truth = additive()
    n = len(y)
    ours = GAM(10, choose_lambda_gcv(X, y, [0.01, 0.1, 1, 10])[0]).fit(X, y).predict(X)
    bs = BSplines(X, df=[10, 10, 10], degree=[3, 3, 3])
    best = min((GLMGam(y, exog=np.ones((n, 1)), smoother=bs, alpha=[a] * 3).fit() for a in (0.03, 0.1, 0.3, 1)),
               key=lambda r: r.gcv)
    rmse = lambda a, b: np.sqrt(np.mean((a - b) ** 2))
    assert rmse(ours, best.fittedvalues) < 0.08          # well inside the noise sd of 0.3
    signal = 2 + truth[0] + truth[1]
    assert rmse(ours, signal) < 0.12 and rmse(best.fittedvalues, signal) < 0.12


def test_logistic_gam_beats_linear_logistic_regression_on_nonlinear_logit():
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, (800, 2))
    eta = 1.5 * np.sin(2 * X[:, 0]) + 1.5 * (X[:, 1] ** 2 - 1.3)
    y = (rng.uniform(size=800) < 1 / (1 + np.exp(-eta))).astype(float)
    g, l = [], []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        m = GAM(8, 1.0, "binomial").fit(X[tr], y[tr])
        g.append(log_loss(y[te], np.clip(m.predict(X[te]), 1e-6, 1 - 1e-6)))
        l.append(log_loss(y[te], LogisticRegression().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]))
    assert np.mean(g) < np.mean(l) - 0.1


def test_gam_components_are_centred_and_predictions_in_range():
    X, y, _ = additive()
    m = GAM(10, 0.1).fit(X, y)
    for j in range(3):
        assert abs(m.component(j, X[:, j]).mean()) < 1e-9
    far = np.array([[100.0, -100.0, 0.0]])
    assert np.isfinite(m.predict(far)).all()                # outside the range, the ends are held constant


def test_poisson_pspline_recovers_a_log_rate():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 6, 600)
    rate = np.exp(1 + 0.8 * np.sin(x))
    y = rng.poisson(rate).astype(float)
    term, beta = poisson_pspline(x, y, 10, 1.0)
    grid = np.linspace(0.2, 5.8, 50)
    est = np.exp(beta[0] + term.basis(grid) @ beta[1:])
    assert np.max(np.abs(np.log(est) - (1 + 0.8 * np.sin(grid)))) < 0.3


def test_backfit_takes_more_sweeps_when_predictors_correlate():
    assert backfit_iterations(0.95) > backfit_iterations(0.0)
