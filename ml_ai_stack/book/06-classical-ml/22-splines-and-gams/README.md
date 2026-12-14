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

**Step functions.** The simplest way to give up linearity is to cut x into B intervals and fit a different constant in each: regress y on the indicators of the bins. The fit equals the bin means. It has B parameters, jumps at the cut points and is flat in between, so it cannot follow a trend inside a bin, and the cut points are arbitrary (moving one changes the fit). It is a spline of degree 0 and the building block of trees ([6.10](../10-decision-trees/README.md)).

**Smoothing splines.** Instead of choosing knots, fit a function g that balances closeness to the data against roughness:

```text
minimize over g:    Σᵢ (yᵢ − g(xᵢ))²  +  λ ∫ g''(t)² dt
```

The integral of the squared second derivative measures total curvature: λ = 0 allows interpolation of every point, and λ → ∞ forces g'' = 0, a straight line. Remarkably, the minimizer over *all* twice-differentiable functions can be written down: it is a **natural cubic spline** with a knot at every distinct xᵢ (Reinsch 1967; Green and Silverman 1994), whose coefficients are shrunk by λ. The penalty makes the n knots harmless. Because the solution is linear in y, it is a **linear smoother**, ĝ = S_λ y with an n × n matrix S_λ, and its **effective degrees of freedom** is df_λ = tr S_λ: it runs from n at λ = 0 down to 2 (the line) as λ → ∞. Instead of λ one can ask for a target df. The leave-one-out error needs no refitting:

```text
LOOCV(λ) = (1/n) Σᵢ ((yᵢ − ĝ_λ(xᵢ)) / (1 − S_λ,ᵢᵢ))²
```

the same leverage formula as for least squares in [6.7](../07-cross-validation-and-tuning/README.md), valid for every linear smoother whose fit with yᵢ replaced by its leave-one-out prediction is unchanged (a property of penalized least squares).

**Local regression (LOESS).** For a target x₀, take the fraction s (the **span**) of the data nearest to x₀, weight those points by a **tricube** function that is 1 at x₀ and fades to 0 at the edge of the neighbourhood, w = (1 − (|x − x₀|/h)³)³ with h the distance to the farthest neighbour, fit a weighted linear (or quadratic) regression in x − x₀ to them, and take its value at x₀. Repeat at every x₀ of interest. The span plays the role of λ: small s follows the data closely (high variance), large s is smooth. A local **constant** fit (a weighted average, the kernel smoother of [6.8](../08-k-nearest-neighbors/README.md)) is biased at the ends of the data, where the neighbours are all on one side; a local **linear** fit corrects the first-order part of that bias, which is why LOESS is local-linear by default. Local regression extends to several variables, but neighbourhoods stop being local beyond about three variables (the curse of dimensionality of [6.8](../08-k-nearest-neighbors/README.md)); a middle path is a **varying-coefficient model**, where the coefficients of a linear model are smooth functions of one variable such as time.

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

**Pointwise standard-error bands.** A fitted curve without an uncertainty band is half an answer. Any basis regression ŷ(x₀) = b(x₀)ᵀβ̂, with b(x₀) the row of basis functions at x₀, has variance b(x₀)ᵀ Cov(β̂) b(x₀) = σ² b(x₀)ᵀ(BᵀB)⁻¹b(x₀), the mean-response interval of [3.12](../../03-probability-and-statistics/12-regression-inference/README.md) applied to the basis. The band is ŷ(x₀) ± 2 SE (exactly ± t₀.₉₇₅·SE below). It is wide where data are scarce and at the ends, where a degree-6 polynomial is least certain. For a logistic polynomial the standard error lives on the **logit scale**: the band is η̂(x₀) ± 2 SE(η̂(x₀)), and *then* both ends are passed through the sigmoid, so it can never leave [0, 1], unlike a band put around the probability itself.

```python
import statsmodels.api as sm
from spline_extras import logistic_prob_band, ols_mean_band

op6 = OrthoPoly(6).fit(x)
X6 = np.column_stack([np.ones(60), op6.transform(x)])
X6_grid = np.column_stack([np.ones(len(grid)), op6.transform(grid)])
fit6, lo6, hi6 = ols_mean_band(X6, y, X6_grid)
ref6 = sm.OLS(y, X6).fit().get_prediction(X6_grid).conf_int(alpha=0.05)
print("band equals statsmodels get_prediction().conf_int():", np.allclose(lo6, ref6[:, 0]) and np.allclose(hi6, ref6[:, 1]))
print("   x   fit   95% band width")
for gx in (0.5, 2.5, 5.0, 7.5, 9.5):
    i = int(np.argmin(np.abs(grid - gx)))
    print(f"{gx:>4.1f} {fit6[i]:>6.2f} {hi6[i] - lo6[i]:>10.2f}")

rng_b = np.random.default_rng(3)
xb = rng_b.uniform(0, 10, 200)
yb = (rng_b.random(200) < 1 / (1 + np.exp(-2.5 * np.sin(xb)))).astype(float)
op5 = OrthoPoly(5).fit(xb)
Xb = np.column_stack([np.ones(200), op5.transform(xb)])
Xb_grid = np.column_stack([np.ones(len(grid)), op5.transform(grid)])
p_hat, p_lo, p_hi = logistic_prob_band(Xb, yb, Xb_grid)
print(f"logistic polynomial: the band stays inside [{p_lo.min():.3f}, {p_hi.max():.3f}]")
lin_fit, lin_lo, lin_hi = ols_mean_band(Xb, yb, Xb_grid)
print(f"a linear-probability band on the same data runs from {lin_lo.min():.2f} to {lin_hi.max():.2f}")
```

Expected output:

```text
band equals statsmodels get_prediction().conf_int(): True
   x   fit   95% band width
 0.5   0.59       0.43
 2.5   0.55       0.39
 5.0  -0.80       0.39
 7.5   0.81       0.37
 9.5   0.07       0.49
logistic polynomial: the band stays inside [0.007, 0.994]
a linear-probability band on the same data runs from -0.18 to 1.18
```

The band equals statsmodels' to rounding error. It is narrowest in the middle of the data and widens toward the edges (compare x = 5 and x = 9.5): extrapolating is where a global polynomial is least reliable, as Step 1 showed. The logistic band is built on the logit scale and stays strictly inside (0, 1); the same idea with a linear-probability model gives bounds below 0 and above 1.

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

### Step 7: step functions (piecewise constants)

Cut the sine data of Step 3 (300 points) at quantiles and regress on the bin indicators. The fit equals the bin means, and a cubic spline with the *same number of parameters* (a cubic with n_params − 4 interior knots) gives it a fair competitor. Functions in [`spline_extras.py`](src/spline_extras.py).

```python
from spline_extras import cubic_spline_cv_mse, step_basis, step_cv_mse, step_edges

edges6 = step_edges(xk, 6)
B6 = step_basis(xk, edges6)
fit_step = predict_ols(fit_ols(B6, yk), B6)
bin_of = np.searchsorted(edges6, xk, side="right")
bin_means = np.array([yk[bin_of == b].mean() for b in range(6)])
print("six-bin step fit equals the bin means:", np.allclose(fit_step, bin_means[bin_of]))
print("cut points (quantiles of x):", edges6.round(2))
print("residual sd inside the bin that holds the steepest part of the wave:",
      round(float(np.std((yk - fit_step)[bin_of == 4])), 3), "(noise sd is 0.3)")

print(f"{'parameters':>11} {'step CV MSE':>12} {'cubic spline CV MSE':>20}")
for n_par in (6, 8, 12, 20):
    print(f"{n_par:>11} {step_cv_mse(xk, yk, n_par):>12.4f} {cubic_spline_cv_mse(xk, yk, n_par):>20.4f}")
```

Expected output:

```text
six-bin step fit equals the bin means: True
cut points (quantiles of x): [1.56 3.13 4.84 6.56 8.21]
residual sd inside the bin that holds the steepest part of the wave: 0.421 (noise sd is 0.3)
 parameters  step CV MSE  cubic spline CV MSE
          6       0.2288               0.1117
          8       0.1648               0.0830
         12       0.1260               0.0858
         20       0.1043               0.0905
```

The step fit equals the bin means, as promised. Inside a bin the wave keeps moving, so the within-bin residual is far above the noise level. With the same budget of parameters the spline's cross-validated error is much smaller (0.11 against 0.23 at six parameters), and even 20 bins (0.104) do not reach the CV error of a spline with 8 parameters (0.083). Step functions are useful when the cut points are natural (age brackets, tax bands) and for interpretability, not as a general-purpose smoother.

### Step 8: smoothing splines, LOOCV and effective degrees of freedom

`scipy.interpolate.make_smoothing_spline(x, y, lam=...)` solves the smoothing-spline problem exactly. Smoothing the unit vectors e₁ … e_n one at a time gives the columns of S_λ, so we can read off df = tr S_λ, the LOOCV shortcut, and check it against honest leave-one-out refits.

```python
from scipy.interpolate import make_smoothing_spline
from spline_extras import lambda_for_df, loocv_brute, loocv_shortcut, smoother_matrix, smoothing_df

rng_s = np.random.default_rng(2)
xs = np.sort(rng_s.uniform(0, 10, 120))
ys = np.sin(xs) + rng_s.normal(0, 0.3, 120)

lams_s = np.logspace(-4, 2, 13)
print(f"{'lambda':>9} {'df = tr S':>10} {'LOOCV':>8}")
cv_s = []
for lam_s in lams_s:
    S = smoother_matrix(xs, lam_s)
    cv_s.append(loocv_shortcut(S, ys))
    print(f"{lam_s:>9.4g} {np.trace(S):>10.2f} {cv_s[-1]:>8.4f}")
lam_cv = float(lams_s[int(np.argmin(cv_s))])
S_best = smoother_matrix(xs, lam_cv)
print(f"LOOCV picks lambda = {lam_cv:.3g} with df = {np.trace(S_best):.2f}")
print("shortcut equals brute-force leave-one-out:", np.isclose(loocv_shortcut(S_best, ys), loocv_brute(xs, ys, lam_cv), rtol=1e-6))
print("S reproduces a straight line exactly:", np.allclose(S_best @ (3 * xs - 2), 3 * xs - 2, atol=1e-8))

lam_df8 = lambda_for_df(xs, 8)
print(f"asking for df = 8 instead gives lambda = {lam_df8:.3f} (check: tr S = {smoothing_df(xs, lam_df8):.3f})")

from gam_scratch import GAM, choose_lambda_gcv
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
g_cv = make_smoothing_spline(xs, ys, lam=lam_cv)
lam_p, _ = choose_lambda_gcv(xs[:, None], ys, [0.001, 0.01, 0.1, 1, 10, 100], n_basis=15)
pspline = GAM(15, lam_p).fit(xs[:, None], ys)
print(f"RMSE against the true sine curve: smoothing spline {rmse(g_cv(xs), np.sin(xs)):.3f}, "
      f"P-spline of Step 5 (GCV, edf {pspline.hat_trace_:.1f}) {rmse(pspline.predict(xs[:, None]), np.sin(xs)):.3f}; "
      f"the two fits differ by {rmse(g_cv(xs), pspline.predict(xs[:, None])):.3f}")
```

Expected output:

```text
   lambda  df = tr S    LOOCV
   0.0001      55.26   0.1670
0.0003162      44.06   0.1461
    0.001      34.45   0.1315
 0.003162      26.65   0.1212
     0.01      20.56   0.1152
  0.03162      15.91   0.1117
      0.1      12.34   0.1089
   0.3162       9.60   0.1069
        1       7.49   0.1088
    3.162       5.89   0.1306
       10       4.67   0.2043
    31.62       3.76   0.3094
      100       3.08   0.3885
LOOCV picks lambda = 0.316 with df = 9.60
shortcut equals brute-force leave-one-out: True
S reproduces a straight line exactly: True
asking for df = 8 instead gives lambda = 0.736 (check: tr S = 8.000)
RMSE against the true sine curve: smoothing spline 0.039, P-spline of Step 5 (GCV, edf 8.2) 0.056; the two fits differ by 0.040
```

LOOCV falls and then rises with λ as usual and picks about 10 effective degrees of freedom, close to the P-spline's 8; the shortcut matches refitting 120 times to 6 digits. Both smoothers recover the curve to within 0.06 (RMSE) and differ from each other by 0.04, which says the same thing as Step 5: the choice between a smoothing spline and a P-spline matters far less than the choice of smoothness.

**Does x enter linearly or smoothly? An ANOVA of additive models.** The nested F-test of [3.12](../../03-probability-and-statistics/12-regression-inference/README.md) works for models with penalized terms if the degrees of freedom are replaced by effective degrees of freedom. Three nested models: (1) y on x₂ alone, (2) x₁ linear plus x₂, (3) a smooth function of x₁ plus x₂. The test of (2) against (1) asks whether x₁ matters linearly, and (3) against (2) whether the relation bends. The F statistic is ((RSS₀ − RSS₁)/(edf₁ − edf₀)) / (RSS₁/(n − edf₁)), referred to an F distribution; this is approximate, and the code (`anova_f`) uses the penalized fit of `semiparametric_fit`.

```python
from spline_extras import anova_f, semiparametric_fit

rng_a = np.random.default_rng(5)
n_a = 300
Xa = np.column_stack([rng_a.uniform(0, 10, n_a), rng_a.uniform(-1, 1, n_a)])
ya = 1 + np.sin(Xa[:, 0]) + 0.8 * Xa[:, 1] + rng_a.normal(0, 0.4, n_a)     # x1 acts through sin(x1), a bend over its range

m1 = semiparametric_fit(Xa, ya, smooth=[], linear=[1])
m2 = semiparametric_fit(Xa, ya, smooth=[], linear=[0, 1])
m3 = semiparametric_fit(Xa, ya, smooth=[0], linear=[1], lam=1.0)
print(f"{'model':>24} {'edf':>6} {'RSS':>8}")
for name, m in (("(1) x2 only", m1), ("(2) x1 linear + x2", m2), ("(3) smooth(x1) + x2", m3)):
    print(f"{name:>24} {m['edf']:>6.2f} {m['rss']:>8.2f}")
for label, (a, b) in (("(2) vs (1): is x1 linearly related to y?", (m1, m2)), ("(3) vs (2): is the relation nonlinear?", (m2, m3))):
    F, d1, d2, p = anova_f(a, b)
    print(f"{label:<42} F = {F:8.2f} on ({d1:.1f}, {d2:.1f}) df, p = {p:.2g}")

rej = 0
for s in range(200):                                                    # calibration: x1 truly linear
    r = np.random.default_rng(100 + s)
    Xs = np.column_stack([r.uniform(0, 10, 150), r.uniform(-1, 1, 150)])
    ys_ = 1 + 0.3 * Xs[:, 0] + 0.8 * Xs[:, 1] + r.normal(0, 0.4, 150)
    rej += anova_f(semiparametric_fit(Xs, ys_, smooth=[], linear=[0, 1]), semiparametric_fit(Xs, ys_, smooth=[0], linear=[1]))[3] < 0.05
print(f"when x1 is truly linear, test (3) vs (2) rejects at 5% in {rej / 200:.1%} of 200 data sets")
```

Expected output:

```text
                   model    edf      RSS
             (1) x2 only   2.00   189.07
      (2) x1 linear + x2   3.00   188.54
     (3) smooth(x1) + x2   7.81    51.16
(2) vs (1): is x1 linearly related to y?   F =     0.83 on (1.0, 297.0) df, p = 0.36
(3) vs (2): is the relation nonlinear?     F =   163.23 on (4.8, 292.2) df, p = 9.8e-81
when x1 is truly linear, test (3) vs (2) rejects at 5% in 6.0% of 200 data sets
```

The first test finds no linear relation at all (p about 0.4), yet the second finds an overwhelming nonlinear one: x₁ matters a great deal, but its effect rises and falls over the range, so a straight line averages to nothing. A linear term alone would have led to dropping the variable. The calibration run shows that the approximate F-test is close to its nominal level (it rejects slightly more often than 5%), enough to use it as a screening tool.

### Step 9: local regression (LOESS)

`loess` implements the algorithm above: the span's nearest points, tricube weights, a weighted line, its value at x₀. It matches `statsmodels.nonparametric.lowess` with `it=0` (no robustness iterations) at the data points. The span is chosen by leave-one-out CV, with each point removed from the data before refitting.

```python
from statsmodels.nonparametric.smoothers_lowess import lowess
from spline_extras import loess, loess_cv_mse

for frac in (0.2, 0.5):
    ref_lw = lowess(ys, xs, frac=frac, it=0, return_sorted=False)
    print(f"span {frac}: ours equals statsmodels lowess to 1e-8: {np.abs(loess(xs, ys, frac, 1) - ref_lw).max() < 1e-8}")

spans = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]
print("span      local linear   local constant   (leave-one-out MSE)")
cv_lin, cv_const = [], []
for s_ in spans:
    cv_lin.append(loess_cv_mse(xs, ys, s_, 1))
    cv_const.append(loess_cv_mse(xs, ys, s_, 0))
    print(f"{s_:>4}  {cv_lin[-1]:>13.4f}  {cv_const[-1]:>14.4f}")
print("best span, local linear:", spans[int(np.argmin(cv_lin))], "| local constant:", spans[int(np.argmin(cv_const))])

x_line = np.sort(np.random.default_rng(2).uniform(0, 10, 100))
y_line = 2 * x_line + np.random.default_rng(3).normal(0, 1, 100)
for degree in (0, 1):
    err = loess(x_line, y_line, 0.3, degree) - 2 * x_line
    print(f"truth is a straight line, degree {degree}: mean |error| at the 3 leftmost points {np.abs(err[:3]).mean():.2f}, "
          f"in the middle {np.abs(err[40:60]).mean():.2f}")
print("local linear reproduces an exact line:", np.allclose(loess(x_line, 2 * x_line + 1, 0.3, 1), 2 * x_line + 1, atol=1e-9))
```

Expected output:

```text
span 0.2: ours equals statsmodels lowess to 1e-8: True
span 0.5: ours equals statsmodels lowess to 1e-8: True
span      local linear   local constant   (leave-one-out MSE)
 0.1         0.1190          0.1150
0.15         0.1119          0.1156
 0.2         0.1097          0.1249
 0.3         0.1190          0.1527
 0.4         0.1508          0.1779
 0.5         0.2143          0.2197
 0.7         0.3442          0.3569
 0.9         0.4055          0.4886
best span, local linear: 0.2 | local constant: 0.1
truth is a straight line, degree 0: mean |error| at the 3 leftmost points 1.52, in the middle 0.11
truth is a straight line, degree 1: mean |error| at the 3 leftmost points 0.43, in the middle 0.09
local linear reproduces an exact line: True
```

Our version agrees with statsmodels to better than 10⁻⁸. Leave-one-out error is smallest at a moderate span (0.2 for the local-linear fit): a smaller span chases noise, a larger one cannot follow the wave. The last block shows why local *linear* is the default. When the truth is a straight line, a local constant fit is badly off at the edges of the data (the neighbours of a boundary point all lie on one side, so their average is pulled inward), by about three and a half times the error of the local-linear fit, which is exact on straight lines (the last line).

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
- A basis regression has pointwise variance b(x₀)ᵀCov(β̂)b(x₀), giving a ±2 SE band that is widest at the edges; for a logistic fit build the band on the logit scale and map it through the sigmoid so it stays in [0, 1].
- Step functions (regress on bin indicators) fit the bin means, miss trends inside bins and depend on arbitrary cuts; a cubic spline with the same number of parameters has far lower CV error.
- A smoothing spline minimizes Σ(yᵢ − g(xᵢ))² + λ∫g''²; the minimizer is a natural cubic spline with a knot at every xᵢ, shrunk by λ. It is a linear smoother ĝ = S_λy with df = tr S_λ from n down to 2, and LOOCV = mean(((yᵢ − ĝᵢ)/(1 − S_ii))²) needs one fit.
- An ANOVA of additive models uses the nested F-test with effective degrees of freedom, and separates "x matters linearly" from "x matters, nonlinearly".
- Local regression fits a weighted line in a tricube neighbourhood (span s, chosen by CV); local linear beats local constant at the boundaries; beyond about three variables local methods hit the curse of dimensionality, and varying-coefficient models are the practical compromise.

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
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 7.2 (step functions), 7.5 (smoothing splines), 7.6 (local regression), 7.8.1-7.8.3 (polynomial regression and step functions, splines, GAMs and the ANOVA of additive models), and the pointwise standard errors of Sections 7.1 and 7.4.
- Reinsch, C. H. (1967). Smoothing by spline functions. *Numerische Mathematik*, 10, 177–183. https://doi.org/10.1007/BF02162161
- Green, P. J., Silverman, B. W. (1994). *Nonparametric Regression and Generalized Linear Models: A Roughness Penalty Approach*. Chapman and Hall.
- Cleveland, W. S. (1979). Robust locally weighted regression and smoothing scatterplots. *Journal of the American Statistical Association*, 74(368), 829–836. https://doi.org/10.1080/01621459.1979.10481038
