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

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Stigler, S. M. (1981). Gauss and the invention of least squares. *The Annals of Statistics*, 9(3), 465–474. https://doi.org/10.1214/aos/1176345451
- White, H. (1980). A heteroskedasticity-consistent covariance matrix estimator and a direct test for heteroskedasticity. *Econometrica*, 48(4), 817–838. https://doi.org/10.2307/1912934
- Efron, B., Hastie, T., Johnstone, I., Tibshirani, R. (2004). Least angle regression. *The Annals of Statistics*, 32(2), 407–499. https://doi.org/10.1214/009053604000000067 (source of the diabetes data)
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 3.1–3.3 (standard errors, t-statistics, F-statistic, collinearity and VIF) and the statsmodels lab in Section 3.6. https://www.statlearning.com
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists*, 1st ed. O'Reilly. Chapter 4, "Regression and Prediction" (confidence and prediction intervals, multicollinearity, heteroskedasticity).
- Seabold, S., Perktold, J. (2010). Statsmodels: econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*, 92–96. https://doi.org/10.25080/Majora-92bf1922-011
