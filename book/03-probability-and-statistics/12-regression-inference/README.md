# 3.12 Statistical inference for regression

> Track: **Deep** · Time: ~80 min · Prerequisites: [3.9 Estimation: MLE and MAP](../09-mle-and-map/README.md), [3.10 Confidence intervals](../10-confidence-intervals/README.md), [3.11 Hypothesis testing and p-values](../11-hypothesis-testing/README.md), [2.4 Linear systems and inverses](../../02-math-foundations/04-linear-systems-and-inverses/README.md)
>
> You will be able to: derive the standard errors of least-squares coefficients, compute t-tests, confidence intervals, R² and the F-test by hand, check them against statsmodels, and recognize when heteroscedasticity or collinearity makes the default numbers wrong.

**Origin.** Adrien-Marie Legendre published the method of least squares in 1805; Carl Friedrich Gauss published his account in 1809 and justified it by assuming normally distributed errors, which is the link to maximum likelihood made in [3.9](../09-mle-and-map/README.md) ([Stigler 1981](#references)). Standard errors that stay valid when the error variance is not constant were introduced to econometrics by Halbert White in 1980 ([White 1980](#references)).

## Why this matters

A regression gives you coefficients. Is the coefficient on "discount" really positive, or would it flip sign on next month's data? Is a feature useless, or merely redundant with another feature? scikit-learn's `LinearRegression` does not answer these questions; it returns point estimates only. Product analysts, economists and scientists use regression mainly for these inference questions, and reading a statsmodels summary table correctly (and knowing when to distrust it) is a basic skill. Machine-learning engineers meet the same ideas in feature attribution, in uncertainty estimates, and in debugging models whose weights swing wildly between retrainings because of collinear features.

## Intuition

Fit a line to 30 noisy points and you get a slope, say 2.1. Draw a fresh 30 points from the same process and refit: 1.8. Again: 2.4. The slope is a statistic, so it has a sampling distribution, just like a sample mean. Its standard deviation is the slope's **standard error**. Once you have that, everything from [3.10](../10-confidence-intervals/README.md) and [3.11](../11-hypothesis-testing/README.md) carries over: estimate ± t·se is a confidence interval, and estimate/se is a t statistic for "the true slope is 0".

What makes a slope precise? Three things: little noise around the line, many points, and x values that are spread out. A seesaw resting on a wide base is hard to tip. If all x values sit close together, small wiggles in y swing the slope a lot.

## The idea, precisely

**Model.** n observations, p columns in the design matrix X (the first column all ones, for the intercept). The linear model with Gaussian errors is

```text
y = Xβ + ε,      ε ~ N(0, σ² I)
```

meaning the errors are independent, have mean 0 and the same variance σ² (**homoscedastic**), and are normal.

**Estimator.** Least squares (the Gaussian MLE, [3.9](../09-mle-and-map/README.md)) gives

```text
β̂ = (XᵀX)⁻¹ Xᵀ y
```

**Its sampling distribution.** Substitute y = Xβ + ε:

```text
β̂ = (XᵀX)⁻¹Xᵀ(Xβ + ε) = β + (XᵀX)⁻¹Xᵀ ε
```

So β̂ is the truth plus a linear function of the noise. Two facts follow. First, E[β̂] = β: least squares is unbiased. Second, using Cov(Aε) = A Cov(ε) Aᵀ with A = (XᵀX)⁻¹Xᵀ:

```text
Cov(β̂) = (XᵀX)⁻¹Xᵀ (σ² I) X(XᵀX)⁻¹ = σ² (XᵀX)⁻¹
```

For one predictor plus intercept, the slope's variance works out to σ² / Σ(xᵢ − x̄)²: more noise means less precision, more spread in x means more. That is the seesaw.

**Estimating σ².** Residuals e = y − Xβ̂ are smaller than the true errors because the fit chased them. The unbiased estimate divides the residual sum of squares by the **residual degrees of freedom** n − p:

```text
σ̂² = RSS / (n − p),   RSS = Σ eᵢ²
se(β̂ⱼ) = √( σ̂² · [(XᵀX)⁻¹]ⱼⱼ )
```

**Tests and intervals.** Under the model, (β̂ⱼ − βⱼ)/se(β̂ⱼ) follows a t distribution with n − p degrees of freedom. So

```text
t-statistic for H₀: βⱼ = 0:    tⱼ = β̂ⱼ / se(β̂ⱼ)
95% confidence interval:       β̂ⱼ ± t₀.₉₇₅, n−p · se(β̂ⱼ)
```

Read a coefficient's test carefully: it asks whether feature j adds anything **given all the other features in the model**. Add or remove another feature and the answer can change.

**Goodness of fit.** With TSS = Σ(yᵢ − ȳ)²:

```text
R²       = 1 − RSS/TSS                        share of variance explained
adj. R²  = 1 − (RSS/(n − p)) / (TSS/(n − 1))  penalizes extra columns
F        = ((TSS − RSS)/(p − 1)) / (RSS/(n − p))
```

The F statistic tests H₀: every coefficient except the intercept is 0, with (p − 1, n − p) degrees of freedom. It can be highly significant even when no single t-test is, which happens when features are correlated with each other.

**Mean response versus a new observation.** At a new input row x₀ the fitted value ŷ₀ = x₀ᵀβ̂ has variance σ²·x₀ᵀ(XᵀX)⁻¹x₀. That gives a confidence interval for the *average* y at x₀. A single new y also has its own noise ε, so its prediction interval uses σ²(1 + x₀ᵀ(XᵀX)⁻¹x₀) and never shrinks below the noise level.

**When the assumptions fail.**

- **Heteroscedasticity** (error variance changes with x, for example spending varies more for rich customers): β̂ is still unbiased, but σ²(XᵀX)⁻¹ is the wrong covariance and the standard errors can be badly off. The **sandwich** estimator replaces σ²I with the squared residuals: Cov(β̂) ≈ (XᵀX)⁻¹ Xᵀ diag(eᵢ²) X (XᵀX)⁻¹ (called HC0; HC1 multiplies by n/(n − p)).
- **Collinearity** (features nearly linear combinations of each other): XᵀX is close to singular, (XᵀX)⁻¹ has huge entries, and standard errors explode. The **variance inflation factor** VIFⱼ = 1/(1 − Rⱼ²), where Rⱼ² comes from regressing feature j on the other features, says how many times larger var(β̂ⱼ) is than it would be with uncorrelated features. Values above 5 or 10 are usually flagged.
- **Dependent errors** (repeated measurements, time series): standard errors are too small. Use clustered or time-series methods.
- **Non-normal errors**: for moderate n the central limit theorem makes the t-based intervals approximately right anyway; this is usually the least important assumption.

### Comparing nested models: the partial F-test

A t-test asks about one coefficient. Often the question is about a group: do these q columns, taken together, add anything? Fit the **small** model (without the columns) and the **big** one (with them), and compare their residual sums of squares:

```text
F = ((RSS_small − RSS_big) / q) / (RSS_big / (n − p_big))
```

Here q is the number of extra columns and p_big the number of columns of the big model. Under the null that all q extra coefficients are 0 (and normal errors), F follows an F distribution with q and n − p_big degrees of freedom. The numerator is the drop in RSS per extra column, the denominator is the noise level estimated by the big model, so F is a signal-to-noise ratio for the group. With q = 1 the F statistic is exactly the square of the t statistic of that column. The overall F-test above is the special case where the small model is the intercept alone.

Why one joint test and not q separate t-tests? With 100 predictors that are all pure noise, each t-test has a 5% chance of a false alarm, so about 5 of them come out "significant" in every fit, and you would nearly always find something. The F-test asks one question and is wrong only 5% of the time. The same test chooses a polynomial degree: compare degree d with degree d − 1 and stop adding powers when the test stops rejecting.

## Build it

The functions live in [`src/regression_inference.py`](src/regression_inference.py).

### Step 1: a coefficient table from scratch

```python
import numpy as np
from regression_inference import add_intercept, ols

rng = np.random.default_rng(0)
n = 30
x = rng.uniform(0, 10, size=n)
y = 1.0 + 2.0 * x + rng.normal(0, 3, size=n)          # true intercept 1, slope 2, sigma 3

res = ols(add_intercept(x), y)
print(f"{'':>10} {'coef':>8} {'se':>7} {'t':>7} {'p':>9} {'95% CI':>18}")
for name, c, s, t, p, lo, hi in zip(["intercept", "x"], res.coef, res.se, res.t, res.p, res.ci_low, res.ci_high):
    print(f"{name:>10} {c:8.3f} {s:7.3f} {t:7.2f} {p:9.2e} [{lo:7.3f}, {hi:7.3f}]")
print(f"sigma_hat = {np.sqrt(res.sigma2):.3f}, R^2 = {res.r2:.3f}, F = {res.f_stat:.1f}")
```

Expected output:

```text
               coef      se       t         p             95% CI
 intercept    1.866   1.041    1.79  8.38e-02 [ -0.266,   3.999]
         x    1.993   0.168   11.89  1.84e-12 [  1.650,   2.336]
sigma_hat = 2.908, R^2 = 0.835, F = 141.4
```

The slope interval contains the true 2; the intercept is not distinguishable from 0 with this much noise, although its true value is 1. With one predictor, F equals t² (11.89² ≈ 141.4).

### Step 2: the standard error really is the spread of the slope

```python
slopes = []
for _ in range(5_000):
    yy = 1.0 + 2.0 * x + rng.normal(0, 3, size=n)     # same x, fresh noise
    slopes.append(ols(add_intercept(x), yy).coef[1])
theory = 3.0 / np.sqrt(((x - x.mean()) ** 2).sum())   # sigma / sqrt(sum (x - x_bar)^2)
print(f"sd of 5,000 refitted slopes: {np.std(slopes):.4f}")
print(f"formula sigma*sqrt([(X'X)^-1]_11) with true sigma: {theory:.4f}")
```

Expected output:

```text
sd of 5,000 refitted slopes: 0.1741
formula sigma*sqrt([(X'X)^-1]_11) with true sigma: 0.1729
```

### Step 3: when the noise is not constant

Now the noise grows with x (standard deviation 0.5·x²). We measure the real coverage of the 95% slope interval built from the classical standard error and from the HC1 sandwich.

```python
from scipy import stats
from regression_inference import robust_se

def slope_coverage(noise_sd, n=100, reps=4_000, seed=1):
    r = np.random.default_rng(seed)
    q = stats.t.ppf(0.975, n - 2)
    hits_classic = hits_robust = 0
    for _ in range(reps):
        xx = r.uniform(0, 10, size=n)
        yy = 1.0 + 2.0 * xx + r.normal(0, 1, size=n) * noise_sd(xx)
        X = add_intercept(xx)
        fit = ols(X, yy)
        se_r = robust_se(X, fit.resid, "HC1")[1]
        hits_classic += abs(fit.coef[1] - 2.0) <= q * fit.se[1]
        hits_robust += abs(fit.coef[1] - 2.0) <= q * se_r
    return hits_classic / reps, hits_robust / reps

print("constant noise    (classic, HC1): %.3f, %.3f" % slope_coverage(lambda xx: 3.0))
print("noise sd = 0.5*x² (classic, HC1): %.3f, %.3f" % slope_coverage(lambda xx: 0.5 * xx ** 2))
```

Expected output:

```text
constant noise    (classic, HC1): 0.953, 0.950
noise sd = 0.5*x² (classic, HC1): 0.876, 0.939
```

With constant noise both are fine. When the noise grows with x, the classical interval claims 95% and delivers about 88%; the sandwich is close to nominal. The cost of using HC standard errors when they are not needed is small, which is why many applied fields report them by default.

### Step 4: a real dataset and collinearity

The diabetes data bundled with scikit-learn ([Efron et al. 2004](#references)) has 442 patients, ten baseline measurements and a measure of disease progression one year later. Features s1 to s6 are blood serum measurements; s1 (total cholesterol), s2 (LDL) and s3 (HDL) are strongly related.

```python
from sklearn.datasets import load_diabetes
from regression_inference import vif

d = load_diabetes(as_frame=True, scaled=False)
df = d.frame
names = d.feature_names
Xd = add_intercept(df[names].to_numpy())
yd = df["target"].to_numpy()
fit = ols(Xd, yd)
print(f"n = {len(yd)}, R^2 = {fit.r2:.3f}, adj R^2 = {fit.adj_r2:.3f}, F = {fit.f_stat:.1f} (p = {fit.f_p:.1e})")
print(f"{'':>4} {'coef':>9} {'se':>8} {'p':>8} {'VIF':>7}")
for name, c, s, p, v in zip(names, fit.coef[1:], fit.se[1:], fit.p[1:], vif(df[names].to_numpy())):
    print(f"{name:>4} {c:9.3f} {s:8.3f} {p:8.4f} {v:7.1f}")
```

Expected output:

```text
n = 442, R^2 = 0.518, adj R^2 = 0.507, F = 46.3 (p = 3.8e-62)
          coef       se        p     VIF
 age    -0.036    0.217   0.8670     1.2
 sex   -22.860    5.836   0.0001     1.3
 bmi     5.603    0.717   0.0000     1.5
  bp     1.117    0.225   0.0000     1.5
  s1    -1.090    0.573   0.0579    59.2
  s2     0.746    0.531   0.1604    39.2
  s3     0.372    0.782   0.6347    15.4
  s4     6.534    5.959   0.2735     8.9
  s5    68.483   15.670   0.0000    10.1
  s6     0.280    0.273   0.3060     1.5
```

BMI, blood pressure and s5 are clearly associated with progression given the others. Now look at s1 and s2: neither is significant at 5%, but their VIFs of 59 and 39 mean their variances are inflated roughly 59 and 39 times by collinearity. "Not significant" here means "cannot be separated from the other cholesterol measures", not "irrelevant". A joint F-test of s1 to s4 together asks the right question; that is Exercise 4.

### Step 5: confidence versus prediction interval

```python
from regression_inference import mean_and_prediction_interval

x0 = Xd.mean(axis=0)                    # an "average" patient
fit0, mean_ci, pred_int = mean_and_prediction_interval(fit, x0)
print(f"fitted progression {fit0:.1f}")
print(f"95% CI for the mean of such patients: [{mean_ci[0]:.1f}, {mean_ci[1]:.1f}]")
print(f"95% prediction interval for one patient: [{pred_int[0]:.1f}, {pred_int[1]:.1f}]")
```

Expected output:

```text
fitted progression 152.1
95% CI for the mean of such patients: [147.1, 157.2]
95% prediction interval for one patient: [45.6, 258.7]
```

The model pins down the *average* progression of average patients to within about ±5, yet it cannot predict an individual better than ±107. Both are honest; they answer different questions.



### Step 6: choosing columns with AIC, BIC and Cp

R² and the residual sum of squares can only improve when a column is added, even a column of noise, so they cannot choose between models of different size. **Occam's razor** says to prefer the simpler model unless the extra terms earn their keep. An *information criterion* turns that into arithmetic: a fit term plus a penalty per parameter. For a Gaussian linear model with n rows and p parameters (the intercept counts), RSS the residual sum of squares, and σ̂²_full the error variance of the model with every candidate column:

```text
AIC  = n ln(RSS/n) + 2p                        (Akaike)
AICc = AIC + 2p(p + 1)/(n − p − 1)             (small-sample correction)
BIC  = n ln(RSS/n) + p ln n                    (Schwarz)
Cp   = RSS/σ̂²_full − n + 2p                    (Mallows)
```

Lower is better. These are the Gaussian log-likelihood versions with constants removed: statsmodels reports the full −2 log L + 2p, which is ours plus the constant n(ln 2π + 1), identical for every model on the same data, so rankings agree. BIC charges ln n per parameter, which exceeds AIC's 2 once n ≥ 8, so BIC picks smaller models. Cp has the same job as AIC: for a model without bias Cp is about p, and ranking by Cp matches ranking by AIC when σ² is known. AICc matters when p is not small relative to n.

With p candidate columns there are 2ᵖ models. **All-subsets** search tries them all, which is feasible only for a dozen columns or so. **Stepwise** search is greedy: *forward* starts empty and adds the column that most improves the criterion, *backward* starts full and drops the least useful, and *both-way* allows either move. It is fast but can miss the best subset.

```python
from itertools import combinations

import statsmodels.api as sm

from model_selection_ols import (aic_ols, aicc_ols, all_subsets, backward_stepwise, bic_ols, cp_ols,
                                 forward_stepwise)

rng_ms = np.random.default_rng(1)
X_ms = rng_ms.normal(size=(200, 10))
y_ms = 1.0 + 3.0 * X_ms[:, 0] - 2.0 * X_ms[:, 3] + 1.5 * X_ms[:, 7] + rng_ms.normal(0, 1, 200)   # 3 real columns, 7 noise
n_ms = len(y_ms)
full_fit = sm.OLS(y_ms, sm.add_constant(X_ms)).fit()
sigma2_full = full_fit.ssr / full_fit.df_resid

print(f"{'size':>4} {'best columns':<26} {'R^2':>6} {'AIC':>8} {'AICc':>8} {'BIC':>8} {'Cp':>7}")
for size in range(0, 7):
    best_cols, best_rss = (), np.sum((y_ms - y_ms.mean()) ** 2)
    for cols in combinations(range(10), size):
        A = sm.add_constant(X_ms[:, list(cols)]) if cols else np.ones((n_ms, 1))
        rss = sm.OLS(y_ms, A).fit().ssr
        if rss < best_rss - 1e-12 or not cols:
            best_cols, best_rss = cols, rss
    p_ms = size + 1
    r2 = 1 - best_rss / np.sum((y_ms - y_ms.mean()) ** 2)
    print(f"{size:>4} {str(list(best_cols)):<26} {r2:6.4f} {aic_ols(best_rss, n_ms, p_ms):8.2f} {aicc_ols(best_rss, n_ms, p_ms):8.2f} "
          f"{bic_ols(best_rss, n_ms, p_ms):8.2f} {cp_ols(best_rss, n_ms, p_ms, sigma2_full):7.2f}")

sm3 = sm.OLS(y_ms, sm.add_constant(X_ms[:, [0, 3, 7]])).fit()
const_ms = n_ms * np.log(2 * np.pi) + n_ms
print("statsmodels AIC minus ours:", round(sm3.aic - aic_ols(sm3.ssr, n_ms, 4), 6), "  n(ln 2pi + 1) =", round(const_ms, 6))

print("forward by BIC :", sorted(forward_stepwise(X_ms, y_ms, "bic")[0]))
print("backward by BIC:", backward_stepwise(X_ms, y_ms, "bic"))
best_sub, best_score, tried = all_subsets(X_ms, y_ms, "bic")
print(f"all subsets by BIC: {best_sub}  ({tried} models tried)")
print("forward by AIC :", sorted(forward_stepwise(X_ms, y_ms, "aic")[0]), "  (AIC penalises less)")
```

Expected output:

```text
size best columns                  R^2      AIC     AICc      BIC      Cp
   0 []                         0.0000   582.64   582.66   585.94 3514.93
   1 [0]                        0.5680   416.75   416.82   423.35 1407.86
   2 [0, 3]                     0.8256   237.38   237.50   247.27  453.61
   3 [0, 3, 7]                  0.9474    -0.36    -0.16    12.83    3.31
   4 [0, 1, 3, 7]               0.9479    -0.16     0.15    16.33    3.56
   5 [0, 2, 3, 4, 7]            0.9483     0.25     0.69    20.04    4.03
   6 [0, 1, 2, 3, 4, 7]         0.9487     0.79     1.38    23.88    4.64
statsmodels AIC minus ours: 567.575413   n(ln 2pi + 1) = 567.575413
forward by BIC : [0, 3, 7]
backward by BIC: [0, 3, 7]
all subsets by BIC: [0, 3, 7]  (1024 models tried)
forward by AIC : [0, 3, 7]   (AIC penalises less)
```

R² rises with every column (the R² column keeps growing after size 3), while AIC, AICc and BIC bottom out at the three real columns. The pasted difference equals n(ln 2π + 1), as promised. The greedy search and the exhaustive search agree here because the signal is clean.

Stepwise methods hide a trap: the final model's p-values and intervals are computed as if you had chosen the columns before seeing the data, which makes them too optimistic. A demonstration on pure noise:

```python
rng_noise = np.random.default_rng(3)
X_noise = rng_noise.normal(size=(100, 20))
y_noise = rng_noise.normal(size=100)                       # y has nothing to do with X
picked = forward_stepwise(X_noise, y_noise, "aic")[0]
noise_fit = sm.OLS(y_noise, sm.add_constant(X_noise[:, picked])).fit()
print("columns kept by forward AIC on pure noise:", sorted(picked))
print("their p-values:", np.round(noise_fit.pvalues[1:], 3), " F-test p =", round(float(noise_fit.f_pvalue), 4))
```

Expected output:

```text
columns kept by forward AIC on pure noise: [4, 6, 9, 10, 16, 17]
their p-values: [0.002 0.105 0.133 0.069 0.093 0.131]  F-test p = 0.0018
```

One column looks highly significant and the overall F-test rejects at 0.2%, although nothing is there. The p-values do not account for the 20 columns that were searched. Safer routes: judge candidate sets by out-of-sample error with cross-validation ([6.7](../../06-classical-ml/07-cross-validation-and-tuning/README.md)), shrink instead of select with the lasso ([6.4](../../06-classical-ml/04-regularization/README.md)), or hold out data for inference after selection.

### Step 7: interactions and main effects

A **main effect** is the relation of one predictor to the response averaged over the others. An **interaction** says the effect of one predictor depends on the value of another. With two numeric predictors:

```text
y = β₀ + β₁x₁ + β₂x₂ + β₁₂ x₁x₂ + ε
```

The slope of x₁ is β₁ + β₁₂x₂, a different value at every x₂. So β₁ alone is the slope of x₁ *when x₂ = 0*, which may be a value that never occurs in the data. **Centering** the predictors (subtracting their means) moves the "zero" to the typical case: β₁ becomes the slope of x₁ at average x₂, and β₁ and β₂ change while the interaction coefficient β₁₂ does not. With a factor g (say, a plan type), `x * C(g)` gives each level its own slope: the slope of x is a baseline slope plus an interaction term for each non-baseline level. The **hierarchy principle** says to keep both main effects whenever their interaction is in the model: dropping a main effect forces its slope to be exactly zero where the other predictor is zero, an arbitrary constraint that changes under centering.

```python
import statsmodels.formula.api as smf
import pandas as pd

from interaction_ols import factor_by_numeric_design, group_slopes, interaction_design

rng_i = np.random.default_rng(0)
a1, a2 = rng_i.normal(2, 1, 4000), rng_i.normal(-1, 1, 4000)
b_i = 1 + 2 * a1 + 3 * a2 + 1.5 * a1 * a2 + rng_i.normal(0, 1, 4000)
raw_i = ols(interaction_design(a1, a2), b_i).coef
cen_i = ols(interaction_design(a1, a2, center=True), b_i).coef
print("raw      [b0, b1, b2, b12]:", np.round(raw_i, 3))
print("centered [b0, b1, b2, b12]:", np.round(cen_i, 3))
print(f"b1 centred = b1 + b12 * mean(x2) = {raw_i[1] + raw_i[3] * a2.mean():.3f}")

g_i = rng_i.choice(["basic", "plus", "pro"], 900)
x_i = rng_i.normal(size=900)
true_slope = {"basic": 1.0, "plus": 2.5, "pro": -0.5}
y_i = np.array([true_slope[k] for k in g_i]) * x_i + rng_i.normal(0, 0.5, 900)
D_i, names_i = factor_by_numeric_design(x_i, g_i)
slopes_i = group_slopes(ols(D_i, y_i).coef, names_i)
print("slopes from the interaction model:", {k: round(v, 4) for k, v in slopes_i.items()})
print("slopes from separate fits:        ", {k: round(float(np.polyfit(x_i[g_i == k], y_i[g_i == k], 1)[0]), 4) for k in ["basic", "plus", "pro"]})
print(smf.ols("y ~ x * C(g)", pd.DataFrame({"x": x_i, "g": g_i, "y": y_i})).fit().params.round(3).to_dict())
```

Expected output:

```text
raw      [b0, b1, b2, b12]: [1.03  1.995 2.988 1.509]
centered [b0, b1, b2, b12]: [-0.896  0.511  5.984  1.509]
b1 centred = b1 + b12 * mean(x2) = 0.511
slopes from the interaction model: {'baseline': 1.0013, 'plus': 2.5203, 'pro': -0.5248}
slopes from separate fits:         {'basic': 1.0013, 'plus': 2.5203, 'pro': -0.5248}
{'Intercept': 0.007, 'C(g)[T.plus]': 0.014, 'C(g)[T.pro]': 0.006, 'x': 1.001, 'x:C(g)[T.plus]': 1.519, 'x:C(g)[T.pro]': -1.526}
```

The interaction coefficient is the same, 1.5-ish, in both fits; only β₁ and β₂ move, as predicted. The baseline level here is the alphabetically first, "basic" (treatment coding, [5.5](../../05-data-science/05-feature-engineering/README.md)), so the baseline slope is its own and each other level's slope is baseline plus the interaction term. The per-group slopes equal separate regressions exactly, but the joint model shares one noise variance across groups and lets you test whether the slopes differ.

**The hierarchy principle in numbers.** The claim that dropping a main effect is arbitrary can be checked. Fit the full model y ~ x₁ + x₂ + x₁x₂, and a reduced model that keeps the product but drops x₁. Then move the zero of x₂ by a constant (a change of origin, such as measuring temperature from 10° instead of 0°) and refit both.

```python
rng_h = np.random.default_rng(11)
n_h = 500
h1, h2 = rng_h.normal(2, 1, n_h), rng_h.normal(1, 1, n_h)
y_h = 1 + 2 * h1 + 1.5 * h2 + 1.0 * h1 * h2 + rng_h.normal(0, 1, n_h)


def fitted_ls(cols, target):
    D = np.column_stack([np.ones(len(target))] + cols)
    return D @ np.linalg.lstsq(D, target, rcond=None)[0]


for shift in (0.0, -1.0):
    h2s = h2 + shift
    full_fit = fitted_ls([h1, h2s, h1 * h2s], y_h)
    red_fit = fitted_ls([h2s, h1 * h2s], y_h)          # product kept, main effect of x1 dropped
    print(f"shift {shift:+.0f}: RSS full {((y_h - full_fit) ** 2).sum():8.2f}, "
          f"RSS without x1 {((y_h - red_fit) ** 2).sum():8.2f}, "
          f"first fitted values full {np.round(full_fit[:2], 3)}, reduced {np.round(red_fit[:2], 3)}")
```

Expected output:

```text
shift +0: RSS full   507.13, RSS without x1  1396.52, first fitted values full [9.447 7.439], reduced [9.428 4.806]
shift -1: RSS full   507.13, RSS without x1  4807.53, first fitted values full [9.447 7.439], reduced [9.454 3.299]
```

The full model's fit does not move at all: shifting x₂ only re-labels the same column space (x₁(x₂ + c) = x₁x₂ + c·x₁, and x₁ is a column). The reduced model forces the slope of x₁ to be exactly zero where the shifted x₂ equals zero, which is a different statement after every shift, so its fit and its error change with the arbitrary choice of origin. Keep the main effects whenever the interaction is in the model, even when their own p-values are large; the p-value of a main effect depends on where zero sits, but the product term's does not.

### Step 8: bootstrap intervals, and the danger of extrapolation

The t-intervals of Step 1 and Step 5 lean on normal errors with constant variance. The **case-resampling bootstrap** ([3.8](../08-sampling-and-bootstrap/README.md)) needs neither: draw rows with replacement, refit, and read the interval from the percentiles of the refitted coefficients. A **bootstrap prediction interval** needs two sources of uncertainty. In each round, resample the rows and refit (that captures uncertainty in the coefficients), predict at the new point, then add one residual drawn at random from the original fit (that captures the noise in a single new observation). The percentiles of those simulated outcomes are the interval. When the noise level changes with x, drawing the residual only from observations near the new point (the `local` variant) respects that.

```python
from regression_bootstrap import (bootstrap_coef_ci, bootstrap_prediction_interval,
                                  bootstrap_prediction_interval_local)
from regression_inference import mean_and_prediction_interval

def line_data(seed, n=100, hetero=False):
    r = np.random.default_rng(seed)
    xx = r.uniform(1, 10, n)
    sd = 0.3 * xx if hetero else np.full(n, 1.5)
    return xx, 2 + 1.5 * xx + r.normal(0, 1, n) * sd

xb, yb = line_data(1, n=150)
Xb = add_intercept(xb)
res_b = ols(Xb, yb)
_, lo_b, hi_b = bootstrap_coef_ci(Xb, yb, n_boot=2000, seed=0)
print(f"slope: t-interval [{res_b.ci_low[1]:.3f}, {res_b.ci_high[1]:.3f}]   bootstrap [{lo_b[1]:.3f}, {hi_b[1]:.3f}]")
x_at = np.array([1.0, 5.0])
print("prediction interval at x=5, analytic :", np.round(mean_and_prediction_interval(res_b, x_at)[2], 2))
print("prediction interval at x=5, bootstrap:", np.round(bootstrap_prediction_interval(Xb, yb, x_at, n_boot=3000, seed=0), 2))

# coverage at x = 9 when the noise grows with x (sd = 0.3 x): true outcomes are simulated
hits = {"analytic": 0, "bootstrap, pooled residuals": 0, "bootstrap, local residuals": 0}
reps_c = 150
for r_c in range(reps_c):
    xh, yh = line_data(r_c, hetero=True)
    Xh = add_intercept(xh)
    x9 = np.array([1.0, 9.0])
    y_new = 2 + 1.5 * 9.0 + np.random.default_rng(10_000 + r_c).normal() * 0.3 * 9.0
    lo, hi = mean_and_prediction_interval(ols(Xh, yh), x9)[2]
    hits["analytic"] += lo <= y_new <= hi
    lo, hi = bootstrap_prediction_interval(Xh, yh, x9, n_boot=200, seed=r_c)
    hits["bootstrap, pooled residuals"] += lo <= y_new <= hi
    lo, hi = bootstrap_prediction_interval_local(Xh, yh, x9, k=20, n_boot=200, seed=r_c)
    hits["bootstrap, local residuals"] += lo <= y_new <= hi
for name, h in hits.items():
    print(f"coverage of the nominal 95% interval at x=9 ({name}): {h / reps_c:.2f}")
```

Expected output:

```text
slope: t-interval [1.405, 1.594]   bootstrap [1.409, 1.581]
prediction interval at x=5, analytic : [ 6.41 12.2 ]
prediction interval at x=5, bootstrap: [ 6.42 12.41]
coverage of the nominal 95% interval at x=9 (analytic): 0.83
coverage of the nominal 95% interval at x=9 (bootstrap, pooled residuals): 0.84
coverage of the nominal 95% interval at x=9 (bootstrap, local residuals): 0.92
```

With constant noise the analytic and bootstrap intervals agree closely. With noise that grows with x, any interval that uses one pooled noise level, whether analytic or bootstrap, is too narrow where the data are noisy and too wide where they are quiet; averaged over all x it still looks fine, which is why the check has to be done at a particular x. Local residuals bring the coverage much closer to 95%. (Coverage has a simulation error of about 0.02 at 150 repetitions.)

**Extrapolation.** Every interval above assumes the fitted relation continues to hold, and it only speaks for x values like those in the data. Fit a line to data with x between 1 and 5 whose real curve is quadratic:

```python
rng_e = np.random.default_rng(0)
xe = rng_e.uniform(1, 5, 40)
ye = xe ** 2 + rng_e.normal(0, 1, 40)               # the truth is x squared
res_e = ols(add_intercept(xe), ye)
for x_new, truth in [(3.0, 9.0), (0.0, 0.0), (20.0, 400.0)]:
    fit_e, _, pi_e = mean_and_prediction_interval(res_e, np.array([1.0, x_new]))
    print(f"x = {x_new:>4}: prediction {fit_e:8.2f}, 95% PI [{pi_e[0]:8.2f}, {pi_e[1]:8.2f}], truth {truth:6.1f}")
```

Expected output:

```text
x =  3.0: prediction    10.77, 95% PI [    7.00,    14.54], truth    9.0
x =  0.0: prediction    -7.27, 95% PI [  -11.34,    -3.19], truth    0.0
x = 20.0: prediction   112.98, 95% PI [  103.91,   122.05], truth  400.0
```

Inside the data the interval covers the truth. At x = 0 the model says the value is negative, an impossible number for a squared quantity, and at x = 20 it is off by a factor of more than three. The interval at x = 20 is only about 18 units wide: its growth with distance from the data is far smaller than the model's real error, because the interval cannot know the line is wrong. Report predictions only inside the range of the training data, and say so when you cannot.

### Step 9: comparing nested models, and choosing a polynomial degree

[`nested_f_test`](src/nested_ftest.py) takes the small design, the big design and the response, and returns F, both degrees of freedom and the p-value. First the two claims above: with one extra column F equals t², and with 100 noise columns the t-tests raise about 5 false alarms per fit while the F-test errs 5% of the time (2,000 simulated fits, 500 rows each).

```python
import statsmodels.api as sm
from statsmodels.stats.anova import anova_lm
from nested_ftest import nested_f_test, null_rejection_rates, poly_design, sequential_poly_tests

rng_f = np.random.default_rng(3)
age = rng_f.uniform(18, 80, 400)
wage = 40 + 0.9 * (age - 18) - 0.012 * (age - 18) ** 2 + rng_f.normal(0, 6, 400)   # a true quadratic

F1, df1, df2, p1 = nested_f_test(poly_design(age, 1), poly_design(age, 2), wage)
t2 = sm.OLS(wage, poly_design(age, 2)).fit().tvalues[2]
print(f"q = 1: F = {F1:.4f}, t^2 = {t2 ** 2:.4f}, df = ({df1}, {df2}), p = {p1:.2e}")

mean_sig, rej_rate = null_rejection_rates(n=500, p=100, reps=2000)
print(f"100 noise predictors: {mean_sig:.2f} significant t-tests per fit on average; F rejects in {rej_rate:.1%} of fits")
```

Expected output:

```text
q = 1: F = 123.0627, t^2 = 123.0627, df = (1, 397), p = 4.31e-25
100 noise predictors: 5.05 significant t-tests per fit on average; F rejects in 5.1% of fits
```

Now the sequential tests for degrees 1 to 5, each against the previous degree, next to statsmodels' `anova_lm` on the same pair of models.

```python
print("degree      F       p   | anova_lm F")
for d, F, p in sequential_poly_tests(age, wage, max_degree=5):
    ref = anova_lm(sm.OLS(wage, poly_design(age, d - 1)).fit(), sm.OLS(wage, poly_design(age, d)).fit())
    print(f"{d:>6} {F:8.3f} {p:7.4f}   | {ref['F'].iloc[1]:8.3f}")
```

Expected output:

```text
degree      F       p   | anova_lm F
     1   65.073  0.0000   |   65.073
     2  123.063  0.0000   |  123.063
     3    0.788  0.3753   |    0.788
     4    0.001  0.9777   |    0.001
     5    3.038  0.0821   |    3.038
```

The tests keep rejecting through degree 2 and then stop: degree 3, 4 and 5 add nothing beyond noise, matching the quadratic that generated the data. The same sequence is how a polynomial degree is chosen in a lab-style analysis ([James et al. 2023](#references), Sections 3.6.6 and 7.8.1); [6.22](../../06-classical-ml/22-splines-and-gams/README.md) compares it with splines and cross-validation, which choose the flexibility by prediction error instead.

### Aside: prediction versus explanation

The same regression serves two goals that need different habits. In **explanatory** modelling the coefficient is the product: you want an unbiased estimate of one variable's effect, which depends on including the right confounders and on causal assumptions ([3.15](../15-causal-inference/README.md)), and you accept some prediction error to get it. In **predictive** modelling the output is a new y, and the only test is out-of-sample error ([6.7](../../06-classical-ml/07-cross-validation-and-tuning/README.md)): collinear or proxy columns that wreck the interpretation of any single coefficient (Step 4) can still improve the predictions. Pick the goal first, because it decides how to select variables, whether to trust a coefficient, and which metric to report ([Shmueli 2010](#references)).

## Use it

statsmodels produces the same numbers, plus a printed summary table.

```python
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

sm_fit = sm.OLS(yd, Xd).fit()
print("coef match:", np.allclose(sm_fit.params, fit.coef))
print("se match:  ", np.allclose(sm_fit.bse, fit.se))
print("p match:   ", np.allclose(sm_fit.pvalues, fit.p))
print("CI match:  ", np.allclose(sm_fit.conf_int(), np.column_stack([fit.ci_low, fit.ci_high])))
print("R2, F:     ", np.allclose([sm_fit.rsquared, sm_fit.rsquared_adj, sm_fit.fvalue],
                                 [fit.r2, fit.adj_r2, fit.f_stat]))

hc1 = sm.OLS(yd, Xd).fit(cov_type="HC1")
print("HC1 se match:", np.allclose(hc1.bse, robust_se(Xd, fit.resid, "HC1")))
print("VIF match:   ", np.allclose([variance_inflation_factor(Xd, j) for j in range(1, Xd.shape[1])],
                                   vif(df[names].to_numpy())))
frame = sm_fit.get_prediction(x0[None, :]).summary_frame(alpha=0.05)
print(frame[["mean", "mean_ci_lower", "mean_ci_upper", "obs_ci_lower", "obs_ci_upper"]].round(1).to_string(index=False))
```

Expected output:

```text
coef match: True
se match:   True
p match:    True
CI match:   True
R2, F:      True
HC1 se match: True
VIF match:    True
 mean  mean_ci_lower  mean_ci_upper  obs_ci_lower  obs_ci_upper
152.1          147.1          157.2          45.6         258.7
```

For a formula interface with named columns, `statsmodels.formula.api.ols("target ~ age + sex + bmi + bp", data=df).fit().summary()` prints the familiar table with coefficients, standard errors, t, p and intervals.

## Common mistakes

- **Reading a coefficient's p-value as "this feature matters on its own".** Each test is conditional on every other feature in the model. Collinear features can each look insignificant while the group matters a lot (Step 4).
- **Reading a coefficient causally.** "Patients with higher s5 progress faster, holding the other measurements fixed" is an association. Whether changing s5 would change progression is a causal question ([3.15](../15-causal-inference/README.md)).
- **Trusting classical standard errors under heteroscedasticity.** Plot residuals against fitted values. A funnel shape means use `cov_type="HC1"` (or HC3), as Step 3 showed.
- **Selecting features by p-value and then reporting the p-values of the survivors.** Stepwise selection uses the data twice; the reported p-values and intervals are too optimistic.
- **Confusing the interval for the mean response with the interval for a new observation.** The first shrinks with n; the second is at least ±1.96σ.

## Summary

- β̂ = (XᵀX)⁻¹Xᵀy is unbiased with Cov(β̂) = σ²(XᵀX)⁻¹; estimate σ² by RSS/(n − p).
- tⱼ = β̂ⱼ/se(β̂ⱼ) with n − p degrees of freedom; 95% CI β̂ⱼ ± t₀.₉₇₅·se. Each test is conditional on the other features.
- R² = 1 − RSS/TSS; the F-test checks all slopes at once; with one predictor F = t².
- Heteroscedasticity breaks classical standard errors; sandwich (HC) standard errors fix them. Collinearity inflates variances by VIF = 1/(1 − Rⱼ²).
- A prediction interval for one new y adds σ² to the mean's variance and never shrinks below the noise.
- AIC = n ln(RSS/n) + 2p, BIC = n ln(RSS/n) + p ln n, Cp = RSS/σ̂²_full − n + 2p choose among models of different size where R² cannot; all-subsets tries 2ᵖ models, forward/backward stepwise are greedy, and p-values after stepwise are too optimistic.
- An interaction β₁₂x₁x₂ makes the slope of x₁ depend on x₂; β₁ is the slope at x₂ = 0, centering changes the main effects but not β₁₂, and main effects stay when the interaction is in the model.
- Bootstrap intervals (resample rows and refit; add a random residual for prediction) need no normality; do not extrapolate beyond the x range of the data, since the intervals do not warn you.
- Explanation wants unbiased interpretable coefficients; prediction wants low out-of-sample error.
- The partial F-test compares nested models: F = ((RSS_small − RSS_big)/q)/(RSS_big/(n − p_big)) for q dropped columns, equal to t² when q = 1; one joint test replaces many t-tests (100 noise predictors give about 5 false t-alarms per fit but a 5% F rejection rate), and sequential F-tests choose a polynomial degree.
- Keep the main effects with an interaction: dropping x₁ while keeping x₁x₂ makes the fit depend on where x₂ is measured from, while the full model's fit does not.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Stigler, S. M. (1981). Gauss and the invention of least squares. *The Annals of Statistics*, 9(3), 465–474. https://doi.org/10.1214/aos/1176345451
- White, H. (1980). A heteroskedasticity-consistent covariance matrix estimator and a direct test for heteroskedasticity. *Econometrica*, 48(4), 817–838. https://doi.org/10.2307/1912934
- Efron, B., Hastie, T., Johnstone, I., Tibshirani, R. (2004). Least angle regression. *The Annals of Statistics*, 32(2), 407–499. https://doi.org/10.1214/009053604000000067 (source of the diabetes data)
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 3.1–3.3 (standard errors, t-statistics, F-statistic, collinearity and VIF) and the statsmodels lab in Section 3.6. https://www.statlearning.com
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists*, 1st ed. O'Reilly. Chapter 4, "Regression and Prediction" (confidence and prediction intervals, multicollinearity, heteroskedasticity).
- Seabold, S., Perktold, J. (2010). Statsmodels: econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*, 92–96. https://doi.org/10.25080/Majora-92bf1922-011
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 4, sections "Model Selection and Stepwise Regression", "Interactions and Main Effects", "Confidence and Prediction Intervals", "The Dangers of Extrapolation" and "Prediction versus Explanation".
- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, 19(6), 716–723. https://doi.org/10.1109/TAC.1974.1100705
- Schwarz, G. (1978). Estimating the dimension of a model. *Annals of Statistics*, 6(2), 461–464. https://doi.org/10.1214/aos/1176344136
- Mallows, C. L. (1973). Some comments on Cp. *Technometrics*, 15(4), 661–675. https://doi.org/10.1080/00401706.1973.10489103
- Shmueli, G. (2010). To explain or to predict? *Statistical Science*, 25(3), 289–310. https://doi.org/10.1214/10-STS330
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 3.2.2 (F-statistic), 3.3.2 (interaction terms and the hierarchical principle), 3.6.6 and 7.8.1 (polynomial degree by nested F-tests). https://www.statlearning.com
