# 3.18 Regression diagnostics: outliers, leverage, influence, and residual plots

> Track: **Deep** · Time: ~85 min · Prerequisites: [3.12 Statistical inference for regression](../12-regression-inference/README.md), [6.2 Linear regression](../../06-classical-ml/02-linear-regression/README.md)
>
> You will be able to: tell an outlier from a high-leverage point from an influential point, compute the hat matrix, standardized residuals and Cook's distance from scratch, check them by deleting cases, and read residual, partial residual and Durbin–Watson diagnostics.

**Origin.** Anscombe (1973) showed four data sets with identical regression output and very different pictures, which made the case for looking at diagnostics. Hoaglin and Welsch (1978) named the hat matrix and its diagonal as the measure of leverage, and R. Dennis Cook (1977) proposed the distance that carries his name. Durbin and Watson (1950, 1951) introduced the statistic for correlated errors ([Cook 1977](#references), [Durbin and Watson 1950](#references)).

## Why this matters

A regression fits all rows at once, but not all rows count equally. A single mistyped value, or one customer far from everyone else, can tilt the line, move a coefficient by more than its standard error, and make a model look good or bad by itself. The summary table of [3.12](../12-regression-inference/README.md) cannot tell you that, because every number in it assumes the model is right and no row is special. Diagnostics are the checks that find the rows and the patterns that break those assumptions: unusual responses (outliers), unusual predictors (leverage), rows that actually change the fit (influence), noise that is not constant, errors that are correlated over time, and curved relations that a straight line misses.

## Intuition

Three different kinds of unusual row, and they are not the same:

- An **outlier** has a response far from the fitted line, at an ordinary x. It has a large residual.
- A **high-leverage** row has an unusual x, far from the other rows. It has the *power* to pull the line toward itself. If it lies on the trend, the line barely moves.
- An **influential** row is one whose removal changes the fit substantially. That needs both: a high-leverage x *and* a response off the trend of the others.

Think of a seesaw. A person sitting at the end (high leverage) can tilt it by a small push, while someone sitting near the middle (low leverage) barely moves it however hard they push. Cook's distance multiplies the push (the residual) by the position (the leverage).

## The idea, precisely

Fit y = Xβ + ε by least squares, with X an n × p matrix including the intercept column. The fitted values are ŷ = Hy with the **hat matrix**

```text
H = X (XᵀX)⁻¹ Xᵀ        ŷ = H y        e = y − ŷ = (I − H) y
```

H "puts the hat on y": it projects y onto the column space of X. It is symmetric and idempotent (H² = H), and its diagonal entries h_ii are the **leverages**.

**Leverage.** The entry h_ii says how much y_i influences its own fitted value: ŷ_i = Σ_j h_ij y_j. From H² = H, h_ii = Σ_j h_ij² ≥ h_ii², so h_ii ≤ 1. Because the model has an intercept, h_ii ≥ 1/n. The trace of a projection equals its rank, so Σ h_ii = p and the average leverage is p/n. A common flag is h_ii > 2p/n (some use 3p/n). In simple regression h_ii = 1/n + (x_i − x̄)²/Σ(x_j − x̄)², which grows with the distance from the mean of x.

**Residuals.** The raw residuals have unequal variances: Var(e_i) = σ²(1 − h_ii), smaller where leverage is high (the line is pulled toward those points). Standardize by that:

```text
r_i = e_i / (σ̂ √(1 − h_ii)),     σ̂² = RSS / (n − p)            (standardized, or internally studentized)
t_i = r_i √((n − p − 1)/(n − p − r_i²))                          (externally studentized: σ̂ estimated without case i)
```

The externally studentized residual follows a t distribution with n − p − 1 degrees of freedom when the model holds, so |t_i| > 2.5 or so is a common flag for an outlier. (With many rows, some will exceed it by chance.) **Always investigate an outlier before removing it:** it may be a data-entry error, which you fix, or a real and informative case, which you keep and perhaps model separately.

**Cook's distance.** Let β̂₍ᵢ₎ be the coefficients fitted without row i. Cook's distance measures the total change in the fitted values, scaled so that it is comparable across data sets:

```text
D_i = (ŷ − ŷ₍ᵢ₎)ᵀ(ŷ − ŷ₍ᵢ₎) / (p σ̂²)   =   r_i² · h_ii / (p (1 − h_ii))
```

The second form comes from the identity β̂ − β̂₍ᵢ₎ = (XᵀX)⁻¹ x_i e_i/(1 − h_ii). Then ŷ − ŷ₍ᵢ₎ = X(β̂ − β̂₍ᵢ₎), and (β̂ − β̂₍ᵢ₎)ᵀXᵀX(β̂ − β̂₍ᵢ₎) = e_i² h_ii/(1 − h_ii)² since x_iᵀ(XᵀX)⁻¹x_i = h_ii. Dividing by pσ̂² and using r_i² = e_i²/(σ̂²(1 − h_ii)) gives the right-hand form: a squared standardized residual times a leverage factor h/(1 − h) that blows up as h → 1. The rule of thumb 4/(n − p − 1) flags a row for a look.

**Non-constant variance, correlated errors, curvature.** Plot the residuals against the fitted values. Without problems the points form a flat band around zero. A funnel (spread growing with the fitted value) is **heteroskedasticity**: coefficient estimates stay unbiased but the classical standard errors are wrong; use robust (sandwich) standard errors from [3.12](../12-regression-inference/README.md). A curve means a missed nonlinear term. A QQ plot of the residuals checks normality; with large n non-normal errors matter little for the coefficients because of the central limit theorem, whereas non-constant variance still changes the standard errors. When rows are ordered in time, errors can be correlated; the **Durbin–Watson** statistic

```text
d = Σ_t (e_t − e_{t−1})² / Σ_t e_t²   ≈ 2 (1 − ρ̂₁)
```

is near 2 for uncorrelated errors, near 0 for strong positive autocorrelation and near 4 for negative, where ρ̂₁ is the lag-1 autocorrelation of the residuals.

**Partial residuals.** To see the relation of y to one predictor x_j after accounting for the others, add the fitted contribution of that predictor back to the residuals: e_i + β̂_j x_ij, plotted against x_ij with the line of slope β̂_j. If the points follow the line, a linear term is right. Curvature shows a nonlinear effect that the linear term misses; chapter [6.22](../../06-classical-ml/22-splines-and-gams/README.md) fits it.

## Build it

The functions live in [`src/regression_diagnostics.py`](src/regression_diagnostics.py).

### Step 1: three kinds of unusual row, one at a time

Forty cases follow y = 3 + 2x + noise. We add a single extra case in three different ways: an **outlier** (ordinary x = 5, response 8 too high), a **leverage** point (x = 22, far to the right but exactly on the trend) and an **influential** point (x = 25, response 12 below the trend).

```python
import numpy as np

from regression_diagnostics import cooks_cutoff, diagnostics, hat_matrix, leave_one_out_cooks

rng = np.random.default_rng(0)
x0 = rng.uniform(0, 10, 40)
y0 = 3 + 2 * x0 + rng.normal(0, 1, 40)
extra = {"outlier": (5.0, 3 + 2 * 5.0 + 8.0), "leverage": (22.0, 3 + 2 * 22.0), "influential": (25.0, 3 + 2 * 25.0 - 12.0)}

print(f"{'extra case':<12} {'slope':>6} {'resid':>7} {'standard.':>10} {'student.':>9} {'leverage':>9} {'Cook D':>8}")
base = diagnostics(np.column_stack([np.ones(40), x0]), y0)
print(f"{'(none)':<12} {base.coef[1]:6.3f}   typical case: |student.| median {np.median(np.abs(base.studentized)):.2f}, "
      f"leverage median {np.median(base.leverage):.3f}, Cook D median {np.median(base.cooks):.4f}")
for name, (xe, ye) in extra.items():
    xx, yy = np.append(x0, xe), np.append(y0, ye)
    dd = diagnostics(np.column_stack([np.ones(41), xx]), yy)
    print(f"{name:<12} {dd.coef[1]:6.3f} {dd.resid[40]:7.2f} {dd.standardized[40]:10.2f} {dd.studentized[40]:9.2f} {dd.leverage[40]:9.3f} {dd.cooks[40]:8.3f}")
n, p = 41, 2
print(f"flags: |student.| > 2.5, leverage > 2p/n = {2 * p / n:.3f}, Cook D > 4/(n-p-1) = {cooks_cutoff(n, p):.3f}")

x = np.append(x0, extra["influential"][0])          # from here on: the data set with the influential point
y = np.append(y0, extra["influential"][1])
X = np.column_stack([np.ones(n), x])
d = diagnostics(X, y)
```

Expected output:

```text
extra case    slope   resid  standard.  student.  leverage   Cook D
(none)        2.047   typical case: |student.| median 0.81, leverage median 0.040, Cook D median 0.0177
outlier       2.039    7.53       4.66      6.92     0.025    0.276
leverage      2.019   -0.60      -0.74     -0.73     0.441    0.214
influential   1.704   -6.32      -5.01     -8.30     0.521   13.697
flags: |student.| > 2.5, leverage > 2p/n = 0.098, Cook D > 4/(n-p-1) = 0.105
```

The outlier has a huge studentized residual (6.9) but low leverage (0.025), so it barely moves the line: the slope goes from 2.047 to 2.039. The leverage point has an unusual x but sits on the trend: leverage 0.44, studentized residual near 0, slope 2.019. The influential point combines both, has a Cook's distance about fifty times that of the others, and drags the slope from 2.05 to 1.70. All three exceed the rule-of-thumb cutoff for Cook's distance, which is only a prompt to look; the size of D_i and the split into residual and leverage tell them apart. That is what "influential" means: the response is off the trend of the others *and* the x is far enough out for it to matter.

### Step 2: the hat matrix

```python
H = hat_matrix(X)
h = np.diag(H)
print("H symmetric:", np.allclose(H, H.T), "  idempotent (H @ H = H):", np.allclose(H @ H, H))
print(f"sum of leverages = {h.sum():.6f} (p = {p});  min {h.min():.4f} >= 1/n = {1 / n:.4f};  max {h.max():.4f} <= 1")
print("H @ y reproduces the fitted values:", np.allclose(H @ y, d.fitted))
simple = 1 / n + (x - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum()
print("simple-regression formula 1/n + (x - mean)^2 / Sxx matches:", np.allclose(h, simple))
```

Expected output:

```text
H symmetric: True   idempotent (H @ H = H): True
sum of leverages = 2.000000 (p = 2);  min 0.0245 >= 1/n = 0.0244;  max 0.5215 <= 1
H @ y reproduces the fitted values: True
simple-regression formula 1/n + (x - mean)^2 / Sxx matches: True
```

### Step 3: Cook's distance, and what it predicts

The formula says what happens when a row is deleted. We check it by actually deleting each row and refitting, then see how the coefficients move.

```python
loo = leave_one_out_cooks(X, y)
print("largest difference between the formula and delete-one refits:", float(np.abs(loo - d.cooks).max()))

keep = np.arange(n) != 40
coef_wo = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
both = np.arange(n) < 40
coef_clean = np.linalg.lstsq(X[both], y[both], rcond=None)[0]
print(f"all 41 rows       : intercept {d.coef[0]:.3f}, slope {d.coef[1]:.3f}")
print(f"without case 40   : intercept {coef_wo[0]:.3f}, slope {coef_wo[1]:.3f}")
print(f"first 40 rows only: intercept {coef_clean[0]:.3f}, slope {coef_clean[1]:.3f}   (truth 3 and 2)")
```

Expected output:

```text
largest difference between the formula and delete-one refits: 1.3145040611561853e-13
all 41 rows       : intercept 4.733, slope 1.704
without case 40   : intercept 3.051, slope 2.047
first 40 rows only: intercept 3.051, slope 2.047   (truth 3 and 2)
```

One row moves the slope from 2.05 to 1.70, far outside its standard error (about 0.06 for these data). The numbers agree with the delete-one refits to rounding error, so Cook's distance is available for all rows from one fit, with no refitting. An *influence plot* shows it at a glance: studentized residual on one axis, leverage on the other, bubble area proportional to Cook's distance. Outliers are far up or down, leverage points far right, and influential cases are the big bubbles in a corner.

```python
# no-run
import matplotlib.pyplot as plt
plt.scatter(d.leverage, d.studentized, s=2000 * d.cooks / d.cooks.max() + 10, alpha=0.5)
plt.axhline(2.5, ls="--"); plt.axhline(-2.5, ls="--"); plt.axvline(2 * p / n, ls="--")
plt.xlabel("leverage h_ii"); plt.ylabel("studentized residual"); plt.show()
```

Do not delete a case just because it is influential. Report the fit with and without it, find out why it is unusual, and delete only if it is an error or outside the population you mean to describe.

### Step 4: residual plots, in numbers

A residual plot is a picture, but its message can be read from a few numbers. We simulate noise whose spread grows with x.

```python
from regression_diagnostics import resid_qq_correlation
from statsmodels.nonparametric.smoothers_lowess import lowess
import statsmodels.api as sm

rng_h = np.random.default_rng(1)
xh = rng_h.uniform(1, 10, 300)
yh = 2 + 1.5 * xh + rng_h.normal(0, 1, 300) * 0.4 * xh              # sd proportional to x
Xh = np.column_stack([np.ones(300), xh])
dh = diagnostics(Xh, yh)
order = np.argsort(dh.fitted)
thirds = np.array_split(order, 3)
print("residual sd by third of the fitted values:", [round(float(dh.resid[idx].std(ddof=1)), 2) for idx in thirds])
print(f"corr(|residual|, fitted) = {np.corrcoef(np.abs(dh.resid), dh.fitted)[0, 1]:.3f}")
smooth = lowess(np.abs(dh.resid), dh.fitted, frac=0.5)
print("lowess of |residual| at low / middle / high fitted:", [round(float(smooth[k, 1]), 2) for k in (10, 150, 289)])
print(f"QQ correlation of the residuals: {resid_qq_correlation(dh.resid):.4f}")

classical = sm.OLS(yh, Xh).fit()
robust = sm.OLS(yh, Xh).fit(cov_type="HC3")
print(f"slope SE, classical {classical.bse[1]:.4f}   robust (HC3) {robust.bse[1]:.4f}")
```

Expected output:

```text
residual sd by third of the fitted values: [1.01, 2.09, 3.47]
corr(|residual|, fitted) = 0.538
lowess of |residual| at low / middle / high fitted: [0.48, 1.49, 2.65]
QQ correlation of the residuals: 0.9792
slope SE, classical 0.0534   robust (HC3) 0.0645
```

The residual spread triples from the lowest to the highest third and |residual| rises with the fitted values: a funnel. The QQ correlation, 0.979, shows only a mild departure from normality (a mixture of different spreads looks like slightly heavy tails), so a QQ plot alone would not name the problem: normality and constant variance are different assumptions. The classical standard error is wrong here; the robust one from [3.12](../12-regression-inference/README.md) accounts for the funnel. To draw these: `plt.scatter(d.fitted, d.resid)`, and `plt.scatter(d.fitted, np.abs(d.resid))` with the lowess curve over it.

### Step 5: the Durbin–Watson statistic

```python
from regression_diagnostics import ar1_noise, durbin_watson

n_t = 400
t_idx = np.arange(n_t)
for rho in (0.0, 0.7, -0.5):
    noise = ar1_noise(n_t, rho, seed=2)
    y_t = 1 + 0.02 * t_idx + noise
    e_t = diagnostics(np.column_stack([np.ones(n_t), t_idx]), y_t).resid
    r1 = np.corrcoef(e_t[1:], e_t[:-1])[0, 1]
    print(f"AR(1) rho = {rho:+.1f}: d = {durbin_watson(e_t):.3f}, 2(1 - r1) = {2 * (1 - r1):.3f}")
```

Expected output:

```text
AR(1) rho = +0.0: d = 1.998, 2(1 - r1) = 2.003
AR(1) rho = +0.7: d = 0.679, 2(1 - r1) = 0.681
AR(1) rho = -0.5: d = 3.028, 2(1 - r1) = 3.034
```

With independent errors d is about 2, with positive autocorrelation d is far below 2, and with negative autocorrelation above 2. Correlated errors leave the coefficients unbiased but make the usual standard errors too small, so confidence intervals are too narrow. Remedies are modelling the time structure ([6.19](../../06-classical-ml/19-time-series-forecasting/README.md)) or autocorrelation-robust standard errors.

### Step 6: partial residuals reveal curvature

```python
from regression_diagnostics import partial_residuals, r_squared_of_fit

rng_p = np.random.default_rng(0)
n_p = 400
u1, u2 = rng_p.uniform(-2, 2, n_p), rng_p.normal(size=n_p)
y_p = 1 + 1.0 * u1 + 1.5 * u1 ** 2 + 0.5 * u2 + rng_p.normal(0, 0.3, n_p)      # x1 acts quadratically
X_p = np.column_stack([np.ones(n_p), u1, u2])
coef_p = np.linalg.lstsq(X_p, y_p, rcond=None)[0]
pr1 = partial_residuals(X_p, y_p, 1)
pr2 = partial_residuals(X_p, y_p, 2)
print("linear fit coefficients:", np.round(coef_p, 3), "  overall R^2 of the linear model:", round(1 - ((y_p - X_p @ coef_p) ** 2).sum() / ((y_p - y_p.mean()) ** 2).sum(), 3))
print(f"partial residuals of x1: R^2 of a line {r_squared_of_fit(u1, pr1, 1):.3f}, of a quadratic {r_squared_of_fit(u1, pr1, 2):.3f}")
print(f"partial residuals of x2: R^2 of a line {r_squared_of_fit(u2, pr2, 1):.3f}, of a quadratic {r_squared_of_fit(u2, pr2, 2):.3f}")
print(f"slope of the partial residuals against x2: {np.polyfit(u2, pr2, 1)[0]:.4f}  (coefficient {coef_p[2]:.4f})")
```

Expected output:

```text
linear fit coefficients: [3.083 1.098 0.517]   overall R^2 of the linear model: 0.363
partial residuals of x1: R^2 of a line 0.331, of a quadratic 0.985
partial residuals of x2: R^2 of a line 0.074, of a quadratic 0.074
slope of the partial residuals against x2: 0.5167  (coefficient 0.5167)
```

The partial residuals of x2 follow a line and their slope is exactly the fitted coefficient. The ones for x1 are bowl-shaped: a quadratic describes them far better than a line, so the straight-line term is the wrong shape for x1. The overall R² of the linear model looks acceptable, which is why a plot is needed. The fix is a more flexible term for x1 (polynomial, spline or GAM; chapter [6.22](../../06-classical-ml/22-splines-and-gams/README.md)).

## Use it

statsmodels computes all of this.

```python
from statsmodels.graphics.regressionplots import plot_ccpr
from statsmodels.stats.outliers_influence import OLSInfluence
from statsmodels.stats.stattools import durbin_watson as sm_dw

fit = sm.OLS(y, X).fit()
infl = OLSInfluence(fit)
print("leverage            matches:", np.allclose(d.leverage, infl.hat_matrix_diag))
print("standardized resid  matches:", np.allclose(d.standardized, infl.resid_studentized_internal))
print("studentized resid   matches:", np.allclose(d.studentized, infl.resid_studentized_external))
print("Cook's distance     matches:", np.allclose(d.cooks, infl.cooks_distance[0]))
print("Durbin-Watson       matches:", np.isclose(durbin_watson(e_t), sm_dw(e_t)))

fig = plot_ccpr(sm.OLS(y_p, X_p).fit(), 1)
points = fig.axes[0].lines[0].get_xydata()
print("plot_ccpr partial residuals match ours:", np.allclose(np.sort(points[:, 1]), np.sort(pr1)))
```

Expected output:

```text
leverage            matches: True
standardized resid  matches: True
studentized resid   matches: True
Cook's distance     matches: True
Durbin-Watson       matches: True
plot_ccpr partial residuals match ours: True
```

`OLSInfluence(fit).summary_frame()` returns all the per-case measures in one table, and `sm.graphics.influence_plot(fit)` draws the influence plot.

## Common mistakes

- **Deleting every flagged case.** Flags are prompts to investigate. Removing points until the fit looks good is a form of selection that makes the final p-values untrustworthy ([3.12](../12-regression-inference/README.md)).
- **Confusing the three kinds of unusual.** A large residual is not high leverage, and high leverage is not influence. Only the combination, shown by Cook's distance, moves the fit.
- **Checking normality and ignoring variance.** Residuals can be normal and still have a spread that grows with the fitted value. Plot residuals against fitted values, not only the QQ plot.
- **Using the raw residual for outlier detection.** Raw residuals are smaller where leverage is high. Use studentized residuals.
- **Applying Durbin–Watson to data with no order.** The statistic is meaningful only if the row order carries meaning, such as time. Shuffled rows can look uncorrelated regardless of the true dependence.
- **Reading the summary R² as evidence that the linear form is right.** A model can have a high R² and a clearly curved partial residual plot.

## Summary

- H = X(XᵀX)⁻¹Xᵀ projects y to ŷ; its diagonal h_ii (leverage) lies in [1/n, 1], sums to p, and is flagged above 2p/n.
- Standardize residuals by σ̂√(1 − h_ii); the externally studentized version is t-distributed, and |t| > 2.5 prompts a look at the case.
- Cook's distance D_i = r_i² h_ii/(p(1 − h_ii)) equals the scaled change in all fitted values when row i is deleted; flag D_i > 4/(n − p − 1). Influence needs both leverage and a large residual.
- Plot residuals against fitted values for funnels (heteroskedasticity) and curves; the QQ plot checks normality, which matters less for large n. Durbin–Watson d ≈ 2(1 − ρ̂₁) checks ordered errors.
- Partial residuals e_i + β̂_j x_ij against x_ij show whether the linear term for x_j has the right shape.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Anscombe, F. J. (1973). Graphs in statistical analysis. *The American Statistician*, 27(1), 17–21. https://doi.org/10.1080/00031305.1973.10478966
- Cook, R. D. (1977). Detection of influential observation in linear regression. *Technometrics*, 19(1), 15–18. https://doi.org/10.1080/00401706.1977.10489493
- Hoaglin, D. C., Welsch, R. E. (1978). The hat matrix in regression and ANOVA. *The American Statistician*, 32(1), 17–22. https://doi.org/10.1080/00031305.1978.10479237
- Durbin, J., Watson, G. S. (1950). Testing for serial correlation in least squares regression I. *Biometrika*, 37(3/4), 409–428. https://doi.org/10.2307/2332391
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 4, section "Testing the Assumptions: Regression Diagnostics" (outliers, influential values, heteroskedasticity, non-normality and correlated errors, partial residual plots and polynomial regression).
- statsmodels documentation: `OLSInfluence`, `durbin_watson`, `plot_ccpr`. https://www.statsmodels.org/stable/
