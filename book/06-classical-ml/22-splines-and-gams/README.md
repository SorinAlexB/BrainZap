# 6.22 Polynomial regression, splines, and generalized additive models

> Track: **Deep** · Time: ~100 min · Prerequisites: [6.2 Linear regression](../02-linear-regression/README.md), [6.4 Regularization](../04-regularization/README.md), [6.7 Cross-validation and tuning](../07-cross-validation-and-tuning/README.md), [3.18 Regression diagnostics](../../03-probability-and-statistics/18-regression-diagnostics/README.md)
>
> You will be able to: fit polynomials, truncated-power splines, natural splines and B-splines by least squares, say why high-degree polynomials fail at the edges, choose the number of knots by cross-validation, and fit an additive model (GAM) by backfitting and by one penalized least-squares problem, including a logistic GAM.

**Origin.** Spline interpolation goes back to Isaac Schoenberg (1946), who named the piecewise polynomials after the flexible drafting strips ("splines") used to draw smooth curves. Carl de Boor's recursion for B-splines (1972) made them computable and numerically stable. Grace Wahba and Peter Craven (1979) introduced generalized cross-validation for choosing the smoothness. Trevor Hastie and Robert Tibshirani (1986, 1990) defined generalized additive models and the backfitting algorithm, and Paul Eilers and Brian Marx (1996) proposed P-splines, a B-spline basis with a simple difference penalty, which is the smoother used here ([Schoenberg 1946](#references), [de Boor 1972](#references), [Wahba and Craven 1979](#references), [Hastie and Tibshirani 1990](#references), [Eilers and Marx 1996](#references)).

## Why this matters

Linear regression assumes that each feature acts on the response along a straight line. Many real relationships bend: price against age falls fast and then levels off, demand against temperature has a minimum, a risk score climbs and saturates. The residual plots of [3.18](../../03-probability-and-statistics/18-regression-diagnostics/README.md) show the bend; this chapter fits it. The first idea, adding powers of x, is easy and goes wrong in a characteristic way: a high-degree polynomial swings wildly at the ends of the data and can be numerically hopeless. Splines keep the flexibility but stay *local*. Generalized additive models then give each feature its own smooth curve and add them up, which keeps the interpretability of a linear model (one curve per feature, readable on its own plot) while capturing bends. They are a standard strong baseline for tabular problems and a bridge to the nonlinear models of the rest of this part.

## Intuition

Fit a straight line to a wave and it misses the wave. Fit one cubic to the whole wave and it still misses; fit a degree-15 polynomial and it follows the data points but flails between and beyond them, because every coefficient affects the curve everywhere.

A spline instead cuts the x-axis at a few points, the **knots**, and fits a cubic on each piece. The pieces are forced to join smoothly: same value, same slope and same curvature at every knot, so the eye sees one smooth curve. Each piece only listens to nearby data, which is why splines do not flail. More knots mean more flexibility; the number of knots is the knob, and cross-validation sets it.

A **generalized additive model** (GAM) does this for several features at once. Instead of y = b₀ + b₁x₁ + b₂x₂ it fits y = b₀ + f₁(x₁) + f₂(x₂), where each f is a smooth curve found from the data. You read the model by plotting each curve, exactly as you would read the coefficients of a linear model. To stop the curves from wiggling through the noise, a **penalty** charges for roughness, and its strength λ plays the role of the ridge penalty of [6.4](../04-regularization/README.md).

## The idea, precisely

**Polynomial regression.** Regress y on 1, x, x², …, x^d. It is linear regression with transformed features, so everything in [6.2](../02-linear-regression/README.md) applies. Two problems: the columns x^j are nearly collinear (the design matrix's condition number grows very fast with d, see [2.17](../../02-math-foundations/17-numerical-stability/README.md)), and the fit is global. **Orthogonal polynomials** replace the columns by combinations that are uncorrelated (a QR decomposition of the Vandermonde matrix), which cures the conditioning but not the global behaviour.

**Truncated power basis.** For knots ξ₁ < … < ξ_K, the cubic spline basis is 1, x, x², x³ and (x − ξ_k)₊³ for each knot, where (u)₊ = max(u, 0). Each truncated cubic is zero left of its knot and grows like a cubic after it, so adding one changes only the third derivative at that knot: the fitted function and its first two derivatives are continuous everywhere, and the third derivative jumps by 6 times the coefficient. A cubic spline with K knots has K + 4 coefficients. Replacing the power 3 by 1 gives continuous piecewise-linear fits; power 0 gives steps.

**Natural cubic splines.** Cubic fits are unstable beyond the outer knots, where there is little data. A natural cubic spline adds the constraint that the function is *linear* outside the boundary knots. With K knots (the two boundary knots included) it has K coefficients, and its fits near the edges have a smaller variance than a plain cubic spline's.

**B-splines.** The truncated power basis is easy to write but its columns grow large and are almost collinear. The B-spline basis spans the same space with local, non-negative bumps that sum to 1, built by the Cox–de Boor recursion: B_{i,0}(x) = 1 on [t_i, t_{i+1}), and

```text
B_{i,d}(x) = (x − t_i)/(t_{i+d} − t_i) · B_{i,d−1}(x) + (t_{i+d+1} − x)/(t_{i+d+1} − t_{i+1}) · B_{i+1,d−1}(x)
```

Each B-spline is nonzero on only d + 2 knot intervals, so the design matrix is banded and well conditioned. Same knots, same space: the least-squares *fit* is identical to the truncated-power fit.

**Choosing the knots.** Place knots at quantiles of x so that each piece holds similar amounts of data, and pick the *number* of knots by K-fold cross-validation ([6.7](../07-cross-validation-and-tuning/README.md)), the same way as any hyperparameter.

**Additive models and penalties.** A GAM models g(E[y]) = b₀ + f₁(x₁) + … + f_p(x_p), with link g (identity for a numeric response, logit for a 0/1 response). Write each f_j as a B-spline expansion B_j(x_j)c_j. A **P-spline** penalizes the squared second differences of neighbouring coefficients, λ·‖D c_j‖², so λ → ∞ forces a straight line (second differences of zero) and λ → 0 an unpenalized, wiggly fit. Stacking all bases into one design matrix D and all penalties into one block-diagonal matrix P, the fit is the single penalized least-squares problem

```text
c = (DᵀD + P)⁻¹ Dᵀy.
```

**Backfitting** reaches the same answer by a loop that never forms the big matrix: smooth the partial residual y − b₀ − Σ_{k≠j} f_k against x_j to update f_j, centre it, move to the next feature, and repeat until nothing changes. **Effective degrees of freedom** is the trace of the smoother matrix S = D(DᵀD + P)⁻¹Dᵀ: it equals the number of columns when λ = 0 and shrinks toward the unpenalized parameters as λ grows. **Generalized cross-validation** scores a λ by n·RSS/(n − tr S)², a leave-one-out-like error obtained from one fit (the same shortcut as the leave-one-out residuals of [3.18](../../03-probability-and-statistics/18-regression-diagnostics/README.md)).

For a 0/1 response, use the logit link and the same loop as logistic regression ([6.5](../05-logistic-regression/README.md)), with the penalty added to every Newton step: **penalized iteratively reweighted least squares**, P-IRLS.

## Build it

The basis code is in [`src/spline_basis.py`](src/spline_basis.py) and the additive models in [`src/gam_scratch.py`](src/gam_scratch.py). Each function returns design-matrix columns without an intercept, so a model is `y ~ 1 + basis(x)`.

### Step 1: polynomials and their edges

Sixty noisy points from y = sin x on [0, 10]. We fit polynomials of degree 3, 9 and 15, measure the error against the true curve on a fine grid, and look at what the fit does just beyond the data. The orthogonal basis is used for the fit so that the numerical conditioning does not hide the statistical issue.

```python
import numpy as np
from spline_basis import (OrthoPoly, bspline_basis, bspline_knot_vector, cubic_spline_cv_curve, fit_ols,
                          natural_cubic_basis, poly_basis, predict_ols, quantile_knots, truncated_power_basis)

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 10, 60))
y = np.sin(x) + rng.normal(0, 0.3, 60)
grid = np.linspace(0, 10, 400)
beyond = np.array([10.5, 11.0])

print("degree  cond(raw)  cond(orthogonal)  RMSE vs truth  |fit| just beyond x = 10")
for d in (3, 9, 15):
    op = OrthoPoly(d).fit(x)
    beta = fit_ols(op.transform(x), y)
    rmse = np.sqrt(np.mean((predict_ols(beta, op.transform(grid)) - np.sin(grid)) ** 2))
    out = np.abs(predict_ols(beta, op.transform(beyond))).max()
    c_raw = np.linalg.cond(np.column_stack([np.ones(60), poly_basis(x, d)]))
    c_orth = np.linalg.cond(np.column_stack([np.ones(60), op.transform(x)]))
    print(f"{d:>6}  {c_raw:>9.1e}  {c_orth:>16.1f}  {rmse:>13.3f}  {out:>10.1f}")
```

Expected output:

```text
degree  cond(raw)  cond(orthogonal)  RMSE vs truth  |fit| just beyond x = 10
     3    1.7e+03               7.7          0.588         0.6
     9    3.1e+10               7.7          0.116         2.7
    15    1.1e+18               7.7          0.137       168.8
```

The raw columns become ill conditioned very quickly (the condition number is the factor by which a rounding error in the data can be amplified in the coefficients), while the orthogonal columns stay near 1. The statistical failure is separate and remains with the orthogonal basis: the cubic is too stiff for the wave (RMSE 0.59), the degree-9 fit is good inside the data (0.12) but already overshoots just past the last point (values near 2.7 although y stays within about ±1), and the degree-15 fit predicts values in the hundreds half a unit beyond the data.

### Step 2: truncated power splines and continuity

Three knots at 2.5, 5 and 7.5 split [0, 10] into four pieces, with a cubic on each. The claim that the function, slope and curvature are continuous at a knot, and that only the third derivative jumps (by 6 times that knot's coefficient), is easy to check numerically. We estimate each derivative from fitted values on both sides of the middle knot with finite differences.

```python
knots = np.array([2.5, 5.0, 7.5])
Bt = truncated_power_basis(x, knots)
beta_t = fit_ols(Bt, y)
f = lambda z: predict_ols(beta_t, truncated_power_basis(np.atleast_1d(z), knots))[0]

k, h = 5.0, 0.05
print(f"jump in the value  : {f(k + 1e-9) - f(k - 1e-9):.1e}")
# slope and curvature: one-sided finite differences just left and right of the knot
slope_l, slope_r = (f(k) - f(k - 1e-4)) / 1e-4, (f(k + 1e-4) - f(k)) / 1e-4
curv_l = (f(k) - 2 * f(k - 1e-2) + f(k - 2e-2)) / 1e-4
curv_r = (f(k + 2e-2) - 2 * f(k + 1e-2) + f(k)) / 1e-4
print(f"jump in the slope  : {slope_r - slope_l:.1e}")
print(f"jump in curvature  : {curv_r - curv_l:.1e}")
# a third difference of a cubic is exact, so one-sided steps of h = 0.05 give the third derivative on each side
d3_l = (f(k) - 3 * f(k - h) + 3 * f(k - 2 * h) - f(k - 3 * h)) / h ** 3
d3_r = (f(k + 3 * h) - 3 * f(k + 2 * h) + 3 * f(k + h) - f(k)) / h ** 3
print(f"jump in 3rd deriv. : {d3_r - d3_l:.3f}   (6 x coefficient of the knot-5 term = {6 * beta_t[5]:.3f})")
```

Expected output:

```text
jump in the value  : 4.3e-10
jump in the slope  : 1.1e-04
jump in curvature  : -3.0e-03
jump in 3rd deriv. : -1.380   (6 x coefficient of the knot-5 term = -1.380)
```

Value, slope and curvature are continuous (the printed jumps are at the level of rounding and finite-difference error, many orders below the third-derivative jump); the third derivative jumps by exactly 6 times the coefficient of that knot's truncated cubic. The coefficient is therefore a direct test of "is there a real change in the cubic at this knot?".

The same space can be written with B-splines, and the fitted curves are identical. The natural spline uses fewer parameters and is linear past the boundary knots, which tames the edges:

```python
t_vec = bspline_knot_vector(x.min(), x.max(), knots)
Bb = bspline_basis(x, t_vec)
fit_b = Bb @ np.linalg.lstsq(Bb, y, rcond=None)[0]
fit_t = predict_ols(beta_t, Bt)
print("truncated power vs B-spline, max difference of fitted values:", f"{np.abs(fit_t - fit_b).max():.1e}")
print("columns: truncated power", Bt.shape[1] + 1, "| B-spline", Bb.shape[1], "(with the intercept)")

nat_knots = np.array([x.min(), 2.5, 5.0, 7.5, x.max()])
Bn = natural_cubic_basis(x, nat_knots)
print("natural spline columns (with the intercept):", Bn.shape[1] + 1)
beta_n = fit_ols(Bn, y)
far = np.array([11.0, 12.0, 13.0])
second_diff = np.diff(predict_ols(beta_n, natural_cubic_basis(far, nat_knots)), 2)
print("natural spline beyond x = 10, second difference (0 means a straight line):", np.round(second_diff, 10))

# how uncertain is each fit at the left edge?  pointwise variance factor z' (B'B)^-1 z
def edge_var(B, z):
    D = np.column_stack([np.ones(len(B)), B])
    z = np.r_[1.0, z]
    return float(z @ np.linalg.solve(D.T @ D, z))

ev_cubic = edge_var(truncated_power_basis(x, knots), truncated_power_basis(np.array([x.min()]), knots)[0])
ev_nat = edge_var(Bn, natural_cubic_basis(np.array([x.min()]), nat_knots)[0])
print(f"variance factor at the left end: cubic spline {ev_cubic:.3f}, natural spline {ev_nat:.3f}")
```

Expected output:

```text
truncated power vs B-spline, max difference of fitted values: 2.1e-13
columns: truncated power 7 | B-spline 7 (with the intercept)
natural spline columns (with the intercept): 5
natural spline beyond x = 10, second difference (0 means a straight line): [0.]
variance factor at the left end: cubic spline 0.407, natural spline 0.184
```

### Step 3: choosing the number of knots by cross-validation

We use a larger sample (300 points) from the same wave and score cubic splines with 0 to 30 quantile-placed interior knots by 5-fold cross-validated mean squared error. Zero interior knots is a single cubic, which cannot follow the wave.

```python
rng_k = np.random.default_rng(1)
xk = np.sort(rng_k.uniform(0, 10, 300))
yk = np.sin(xk) + rng_k.normal(0, 0.3, 300)
curve = cubic_spline_cv_curve(xk, yk, [0, 1, 2, 3, 5, 8, 15, 30])
for kk, mse in curve.items():
    print(f"interior knots {kk:>2}: CV MSE {mse:.4f}")
best_k = min(curve, key=curve.get)
print(f"best: {best_k} knots, CV MSE {curve[best_k]:.4f}; the noise variance is 0.09, the floor for any model")
```

Expected output:

```text
interior knots  0: CV MSE 0.4278
interior knots  1: CV MSE 0.0909
interior knots  2: CV MSE 0.1117
interior knots  3: CV MSE 0.0856
interior knots  5: CV MSE 0.0834
interior knots  8: CV MSE 0.0858
interior knots 15: CV MSE 0.0907
interior knots 30: CV MSE 0.2199
best: 5 knots, CV MSE 0.0834; the noise variance is 0.09, the floor for any model
```

The curve is the familiar U shape of [6.3](../03-bias-variance-and-overfitting/README.md): too few knots underfit (high bias), too many chase noise (high variance). The minimum sits at a moderate number of knots, and anything from 1 to 15 knots is within the fold-to-fold noise of it (the CV MSE cannot go much below the noise variance of 0.09), so the choice is not delicate. A single cubic (0 knots) is about five times worse, and 30 knots start to overfit. With knots placed by quantiles you never have to guess where the bend is.

### Step 4: an additive model, by backfitting

Now three features. The response depends on the first through sin(1.5 x₁), on the second through ½x₂² and not at all on the third. A linear model cannot describe either bend. Each feature gets a P-spline term of 10 basis functions.

```python
from gam_scratch import GAM, backfit, choose_lambda_gcv

rng_g = np.random.default_rng(0)
n_g = 400
Xg = rng_g.uniform(-3, 3, (n_g, 3))
truth_g = [np.sin(1.5 * Xg[:, 0]), 0.5 * Xg[:, 1] ** 2, np.zeros(n_g)]
yg = 2 + truth_g[0] + truth_g[1] + rng_g.normal(0, 0.3, n_g)

b0, comps, sweeps = backfit(Xg, yg, n_basis=10, lam=0.1)
print(f"backfitting converged in {sweeps} sweeps; intercept {b0:.3f} (the mean of y)")
for j in range(3):
    t = truth_g[j] - truth_g[j].mean()
    print(f"feature {j + 1}: RMSE of the fitted curve against the truth {np.sqrt(np.mean((comps[j] - t) ** 2)):.3f}")

lin = np.linalg.lstsq(np.column_stack([np.ones(n_g), Xg]), yg, rcond=None)[0]
print(f"linear model RMSE against the noiseless signal: {np.sqrt(np.mean((np.column_stack([np.ones(n_g), Xg]) @ lin - (2 + truth_g[0] + truth_g[1])) ** 2)):.3f}")
print(f"additive model RMSE against the noiseless signal: {np.sqrt(np.mean((b0 + sum(comps) - (2 + truth_g[0] + truth_g[1])) ** 2)):.3f}")
```

Expected output:

```text
backfitting converged in 13 sweeps; intercept 3.444 (the mean of y)
feature 1: RMSE of the fitted curve against the truth 0.037
feature 2: RMSE of the fitted curve against the truth 0.038
feature 3: RMSE of the fitted curve against the truth 0.049
linear model RMSE against the noiseless signal: 1.383
additive model RMSE against the noiseless signal: 0.073
```

The backfit curves are within about 0.05 of the planted functions, against noise of 0.3 per observation, and the flat third curve is recovered as nearly flat. The linear model, even with all three features, misses the signal by an order of magnitude more, because a line is the wrong shape for both curved effects.

The partial residual plot of [3.18](../../03-probability-and-statistics/18-regression-diagnostics/README.md) shows the same thing from the linear side: the partial residuals e + β̂ⱼxⱼ of the *linear* fit, averaged in bins of xⱼ, trace out the curve that the GAM fits directly.

```python
resid = yg - np.column_stack([np.ones(n_g), Xg]) @ lin
bins = np.quantile(Xg[:, 0], np.linspace(0, 1, 9))
which = np.clip(np.digitize(Xg[:, 0], bins[1:-1]), 0, 7)
pr = resid + lin[1] * Xg[:, 0]
centres = np.array([Xg[which == b, 0].mean() for b in range(8)])
pr_means = np.array([pr[which == b].mean() for b in range(8)])
m_g = GAM(10, 0.1).fit(Xg, yg)
gam_at = m_g.component(0, centres)
print("bin centre   mean partial residual (linear fit)   GAM curve f1")
for c_, p_, g_ in zip(centres, pr_means - pr_means.mean(), gam_at):
    print(f"{c_:>10.2f}   {p_:>28.2f}   {g_:>10.2f}")
```

Expected output:

```text
bin centre   mean partial residual (linear fit)   GAM curve f1
     -2.65                           0.54         0.73
     -1.92                          -0.09        -0.32
     -0.97                          -0.90        -1.05
     -0.18                          -0.04        -0.34
      0.55                           0.67         0.69
      1.30                           0.79         0.89
      2.03                          -0.23         0.07
      2.60                          -0.74        -0.71
```

### Step 5: choosing the smoothness, and effective degrees of freedom

Backfitting with a fixed λ gives the same fit as the joint penalized least-squares solution (the class `GAM`). We check that, then pick λ by generalized cross-validation and watch the effective degrees of freedom fall as the penalty grows.

```python
print("backfit equals the joint penalized solution:", np.allclose(b0 + sum(comps), m_g.predict(Xg), atol=1e-7))

lams = [0.01, 0.1, 1, 10, 1e3, 1e5]
lam_best, gcv_scores = choose_lambda_gcv(Xg, yg, lams)
print("lambda     effective df    GCV")
for lam_, s_ in zip(lams, gcv_scores):
    edf = GAM(10, lam_).fit(Xg, yg).hat_trace_
    print(f"{lam_:>8g}  {edf:>12.2f}  {s_:>8.4f}")
print("GCV picks lambda =", lam_best)
print("a linear model on 3 features has 4 degrees of freedom; at lambda = 1e5 the GAM is almost linear")
```

Expected output:

```text
backfit equals the joint penalized solution: True
lambda     effective df    GCV
    0.01         27.59    0.0985
     0.1         25.12    0.0973
       1         19.10    0.0984
      10         12.89    0.1504
    1000          5.13    1.2714
  100000          4.02    1.9931
GCV picks lambda = 0.1
a linear model on 3 features has 4 degrees of freedom; at lambda = 1e5 the GAM is almost linear
```

At λ near 0 the fit uses about 28 degrees of freedom (the intercept plus 9 free dimensions for each of the three centred curves) and starts to chase noise; at λ = 10⁵ the effective degrees of freedom approach the 4 of a straight-line model, and the GCV score rises because the bends are lost. GCV is smallest in between.

### Step 6: a logistic GAM

For a 0/1 response, the linear predictor is a sum of smooth curves and the link is the logit. Here the log-odds depend on sin(2x₁) and on x₂², so the classes are separated by a curved boundary that a linear logistic regression cannot draw. We compare 5-fold cross-validated log-loss ([6.6](../06-evaluation-metrics/README.md)) of the P-IRLS GAM with a plain logistic regression.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold

rng_l = np.random.default_rng(1)
Xl = rng_l.uniform(-2, 2, (800, 2))
eta = 1.5 * np.sin(2 * Xl[:, 0]) + 1.5 * (Xl[:, 1] ** 2 - 1.3)
yl = (rng_l.uniform(size=800) < 1 / (1 + np.exp(-eta))).astype(float)

ll_gam, ll_lin = [], []
for tr, te in KFold(5, shuffle=True, random_state=0).split(Xl):
    gm = GAM(8, 1.0, "binomial").fit(Xl[tr], yl[tr])
    ll_gam.append(log_loss(yl[te], np.clip(gm.predict(Xl[te]), 1e-6, 1 - 1e-6)))
    ll_lin.append(log_loss(yl[te], LogisticRegression().fit(Xl[tr], yl[tr]).predict_proba(Xl[te])[:, 1]))
print(f"5-fold log-loss: logistic regression {np.mean(ll_lin):.3f}, logistic GAM {np.mean(ll_gam):.3f}")

gm = GAM(8, 1.0, "binomial").fit(Xl, yl)
print("fitted log-odds curve f1 at x1 = -1.5, -0.8, 0, 0.8, 1.5:", gm.component(0, np.array([-1.5, -0.8, 0, 0.8, 1.5])).round(2))
print("true 1.5 sin(2 x1) (centred on the data):", (1.5 * np.sin(2 * np.array([-1.5, -0.8, 0, 0.8, 1.5])) - 1.5 * np.sin(2 * Xl[:, 0]).mean()).round(2))
```

Expected output:

```text
5-fold log-loss: logistic regression 0.690, logistic GAM 0.447
fitted log-odds curve f1 at x1 = -1.5, -0.8, 0, 0.8, 1.5: [-0.48 -0.98  0.08  1.12  0.44]
true 1.5 sin(2 x1) (centred on the data): [-0.17 -1.46  0.04  1.54  0.25]
```

A logistic regression with a constant log-loss of about 0.69 has learned almost nothing: both effects are symmetric bends around zero, so no straight line helps. The GAM cuts the loss clearly and recovers the shape of f₁.

## Use it

scikit-learn builds spline features with `SplineTransformer`, and a ridge regression on top of them is a penalized spline regression. statsmodels has `GLMGam` with `BSplines` for additive models with penalties and reports effective degrees of freedom and a GCV score. Neither implementation penalizes exactly as ours (statsmodels penalizes the integral of the squared second derivative; ours penalizes second differences of coefficients; scikit-learn's knot vector is extended past the data instead of repeated), so fitted curves agree closely rather than to the last digit.

```python
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from statsmodels.gam.api import BSplines, GLMGam

for n_knots in (4, 8, 16):
    pipe = make_pipeline(SplineTransformer(degree=3, n_knots=n_knots), RidgeCV(alphas=np.logspace(-4, 2, 13)))
    cv = -cross_val_score(pipe, xk[:, None], yk, cv=KFold(5, shuffle=True, random_state=0),
                           scoring="neg_mean_squared_error").mean()
    print(f"SplineTransformer({n_knots} knots) + ridge: CV MSE {cv:.4f}")

smoother = BSplines(Xg, df=[10, 10, 10], degree=[3, 3, 3])
fits = {a: GLMGam(yg, exog=np.ones((n_g, 1)), smoother=smoother, alpha=[a] * 3).fit() for a in (0.03, 0.1, 0.3, 1.0)}
a_best = min(fits, key=lambda a: fits[a].gcv)
g_sm = fits[a_best]
ours = GAM(10, lam_best).fit(Xg, yg).predict(Xg)
signal = 2 + truth_g[0] + truth_g[1]
rmse = lambda a, b: np.sqrt(np.mean((a - b) ** 2))
print(f"statsmodels GLMGam, alpha chosen by GCV = {a_best}: effective df {g_sm.edf.sum():.1f}")
print(f"RMSE against the noiseless signal: ours {rmse(ours, signal):.3f}, statsmodels {rmse(g_sm.fittedvalues, signal):.3f}")
print(f"RMSE between the two fits: {rmse(ours, g_sm.fittedvalues):.3f}  (noise sd is 0.3)")
```

Expected output:

```text
SplineTransformer(4 knots) + ridge: CV MSE 0.1080
SplineTransformer(8 knots) + ridge: CV MSE 0.0841
SplineTransformer(16 knots) + ridge: CV MSE 0.0897
statsmodels GLMGam, alpha chosen by GCV = 0.3: effective df 18.5
RMSE against the noiseless signal: ours 0.073, statsmodels 0.077
RMSE between the two fits: 0.039  (noise sd is 0.3)
```

The two GAM fits differ by far less than the noise: they are the same kind of model with two reasonable definitions of "rough". The spline-plus-ridge pipeline shows that a penalized spline regression is available in one line when there is a single feature; use `GLMGam` (or R's `mgcv`) for several features with separate smoothness per feature and for confidence bands.

## Common mistakes

- **Using a high-degree polynomial for a smooth bend.** Beyond degree 4 or 5 the fit oscillates and extrapolates wildly; use a spline or a low-degree polynomial plus a transform.
- **Reading raw polynomial coefficients.** Raw x, x², x³ are nearly collinear, so their coefficients are unstable and individually meaningless. Look at the fitted curve, or use orthogonal polynomials.
- **Placing knots by hand where "it looks like a bend".** That is tuning on the training data. Use quantile knots and cross-validate the number.
- **Extrapolating a spline or GAM.** Outside the range of the training data the curve has no data behind it. A cubic spline continues as a cubic, which can explode; a natural spline continues as a line; our GAM holds the ends constant. None is a prediction you should trust.
- **Forgetting that each GAM curve is only defined up to a constant.** The curves are centred to average zero on the data, and the intercept carries the level. Compare shapes, not heights.
- **Treating effective degrees of freedom as a count of features.** A curve with edf near 1 is a straight line; with edf near the basis size it is unpenalized and probably overfit.

## Summary

- Polynomials are linear regression on x^j; high degrees are ill conditioned (use orthogonal polynomials for the numerics) and global, so they oscillate and extrapolate badly.
- A cubic spline is a cubic on each piece between knots with continuous value, slope and curvature; the truncated power basis (1, x, x², x³, (x − ξ)₊³) has K + 4 columns for K knots, and the third-derivative jump at a knot is 6 times its coefficient.
- Natural splines are linear beyond the boundary knots and have smaller edge variance; B-splines span the same space with local, well-conditioned bumps (Cox–de Boor), giving identical fits.
- Place knots at quantiles and choose their number by cross-validation: too few underfit, too many overfit.
- A GAM g(E[y]) = b₀ + Σ fⱼ(xⱼ) with P-spline terms is fitted by backfitting or by one penalized least-squares system, with λ chosen by GCV and effective df = tr S; the logistic version uses P-IRLS. Plot each fⱼ to read the model.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Schoenberg, I. J. (1946). Contributions to the problem of approximation of equidistant data by analytic functions. *Quarterly of Applied Mathematics*, 4, 45–99 and 112–141.
- de Boor, C. (1972). On calculating with B-splines. *Journal of Approximation Theory*, 6(1), 50–62. https://doi.org/10.1016/0021-9045(72)90080-9
- Wahba, G., Craven, P. (1979). Smoothing noisy data with spline functions. *Numerische Mathematik*, 31, 377–403. https://doi.org/10.1007/BF01404567
- Hastie, T., Tibshirani, R. (1990). *Generalized Additive Models*. Chapman and Hall.
- Eilers, P. H. C., Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. *Statistical Science*, 11(2), 89–121. https://doi.org/10.1214/ss/1038425655
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 4, section "Polynomial and Spline Regression" and "Generalized Additive Models".
- Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer. Chapter 5 (basis expansions and regularization, natural splines) and Section 9.1 (additive models).
- scikit-learn documentation: `SplineTransformer`. statsmodels documentation: `statsmodels.gam.api.GLMGam` and `BSplines`.
