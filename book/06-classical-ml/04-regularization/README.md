# 6.4 Regularization: ridge, lasso, elastic net

> Track: **Core** · Time: ~90 min · Prerequisites: [6.2 Linear regression](../02-linear-regression/README.md), [6.3 Bias, variance, and overfitting](../03-bias-variance-and-overfitting/README.md), [2.8 Singular value decomposition](../../02-math-foundations/08-singular-value-decomposition/README.md)
>
> You will be able to: derive ridge regression's closed form and its shrinkage factors, derive the soft-thresholding update and solve the lasso by coordinate descent, verify a lasso solution with its optimality conditions, and reproduce scikit-learn's `Ridge`, `Lasso`, and `ElasticNet` coefficients after converting between their different objective scalings.

**Origin.** Arthur Hoerl and Robert Kennard introduced ridge regression in 1970 to stabilize least squares with correlated inputs ([Hoerl and Kennard 1970](#references)); the same idea appears earlier in Andrey Tikhonov's work on ill-posed problems. Robert Tibshirani proposed the lasso in 1996 ([Tibshirani 1996](#references)), Hui Zou and Trevor Hastie the elastic net in 2005 ([Zou and Hastie 2005](#references)). Coordinate descent became the standard lasso solver after Friedman, Hastie, Höfling, and Tibshirani showed how fast it is ([Friedman et al. 2007](#references)); it is the algorithm inside glmnet and scikit-learn.

## Why this matters

In 6.2 the diabetes model gave the two cholesterol measurements s1 and s2 weights of −792 and +477: huge, opposite in sign, and meaningless. In genomics, text, or any data set with more features than rows, plain least squares does not even have a unique answer. Regularization is the standard cure: add a penalty on the size of the weights, trade a little bias for a large cut in variance ([6.3](../03-bias-variance-and-overfitting/README.md)), and, with the lasso, get automatic feature selection. The same penalty reappears as weight decay in every neural network you will train.

## Intuition

Least squares asks: which weights fit the training data best? Regularization asks: which weights fit well *without being large*? You pay for fit error and for weight size, and a knob α sets the exchange rate.

- **Ridge** charges the sum of squared weights. Doubling a weight quadruples its cost, so ridge hates big weights and tolerates many small ones. It shrinks everything toward zero but rarely makes anything exactly zero.
- **Lasso** charges the sum of absolute weights. Every unit of weight costs the same, however small the weight. A feature that does not reduce the fit error by at least α per unit of weight is not worth any weight at all, so the lasso sets it to exactly zero.

A picture helps. Regularization is equivalent to minimizing the fit error subject to a budget on the weights: ‖w‖² ≤ t for ridge, a disc; ‖w‖₁ ≤ t for the lasso, a diamond with corners on the axes. The contours of the squared error are ellipses around the least-squares solution. The solution is where the smallest ellipse touches the budget region. A disc has no corners, so the touching point is generically off the axes; a diamond's corners stick out, so the ellipse often touches it first at a corner, where some coordinates are exactly zero.

## The idea, precisely

Throughout, X is n × d, y has length n, and the intercept b is **not** penalized (penalizing it would make predictions depend on where zero is on the y scale). We handle b by centring: subtract the column means from X and the mean from y, fit w with no intercept, then set b = ȳ − x̄ᵀw. Below, X and y denote the centred data.

**Scale the features first.** A penalty on |wⱼ| is unit-dependent: measure a feature in grams instead of kilograms and its weight shrinks 1000 times, so its penalty almost vanishes. Standardize every feature (mean 0, standard deviation 1) before fitting, unless the features already share a scale.

### Ridge

scikit-learn's `Ridge` minimizes

```text
J(w) = ‖y − Xw‖² + α‖w‖²
```

Its gradient is −2Xᵀ(y − Xw) + 2αw. Setting it to zero:

```text
(XᵀX + αI) w = Xᵀy        so   ŵ_ridge = (XᵀX + αI)⁻¹ Xᵀy
```

For α > 0 the matrix XᵀX + αI is always invertible: its eigenvalues are those of XᵀX (all ≥ 0) plus α. So ridge has a unique solution even with duplicated columns or d > n, and adding α also lowers the condition number from λ_max/λ_min to (λ_max + α)/(λ_min + α).

**Shrinkage, seen through the SVD.** Write X = U diag(d) Vᵀ ([2.8](../../02-math-foundations/08-singular-value-decomposition/README.md)). Substituting,

```text
ŵ_ridge = V diag( dⱼ / (dⱼ² + α) ) Uᵀ y,     Xŵ_ridge = Σⱼ uⱼ · [dⱼ² / (dⱼ² + α)] · (uⱼᵀ y)
```

Least squares is the case α = 0, with every factor dⱼ²/(dⱼ² + α) equal to 1. Ridge multiplies the component of the fit along each principal direction uⱼ by dⱼ²/(dⱼ² + α): directions with large singular values (where the data vary a lot and the estimate is reliable) are barely touched, and directions with tiny dⱼ (where least squares was amplifying noise) are shrunk hard. That is exactly the s1/s2 problem: their difference is a low-variance direction.

**Bayesian view.** If y = Xw + ε with Gaussian noise of variance σ², and the prior on each weight is Normal(0, τ²), then the MAP estimate ([3.9](../../03-probability-and-statistics/09-mle-and-map/README.md)) minimizes ‖y − Xw‖²/(2σ²) + ‖w‖²/(2τ²), which is ridge with α = σ²/τ². A Laplace prior d(wⱼ) ∝ exp(−|wⱼ|/s) gives the lasso in the same way: the MAP estimate minimizes ‖y − Xw‖²/(2σ²) + ‖w‖₁/s, which is `Lasso` with α = σ²/(n·s) under scikit-learn's 1/(2n) scaling.

### Lasso

scikit-learn's `Lasso` minimizes

```text
J(w) = (1/(2n)) ‖y − Xw‖² + α ‖w‖₁,        ‖w‖₁ = Σⱼ |wⱼ|
```

Note the 1/(2n): the same α means something different for `Ridge` and `Lasso`. There is no closed form, because |w| has a kink at zero. But the problem is convex, and one coordinate at a time it is easy.

**One coordinate, derived.** Fix every weight except wⱼ. Let xⱼ be column j and r₋ⱼ = y − Σ_{k≠j} xₖwₖ the **partial residual**, what is left for wⱼ to explain. As a function of wⱼ alone,

```text
J(wⱼ) = (1/(2n)) ‖r₋ⱼ − xⱼ wⱼ‖² + α|wⱼ| + const
      = (zⱼ/2) wⱼ² − ρⱼ wⱼ + α|wⱼ| + const,    zⱼ = ‖xⱼ‖²/n,  ρⱼ = xⱼᵀ r₋ⱼ / n
```

For wⱼ > 0 the derivative is zⱼwⱼ − ρⱼ + α, zero at wⱼ = (ρⱼ − α)/zⱼ, which is positive only if ρⱼ > α. For wⱼ < 0 it is zⱼwⱼ − ρⱼ − α, zero at (ρⱼ + α)/zⱼ, negative only if ρⱼ < −α. If |ρⱼ| ≤ α neither works and the minimum is at the kink, wⱼ = 0 (there the **subgradient**, the set of slopes of lines touching |w| from below, is [−1, 1], and 0 ∈ −ρⱼ + α[−1, 1] exactly when |ρⱼ| ≤ α). All three cases in one formula:

```text
wⱼ = S(ρⱼ, α) / zⱼ,      S(z, t) = sign(z) · max(|z| − t, 0)
```

S is the **soft-thresholding** operator: move z toward zero by t, and stop at zero. ρⱼ/zⱼ is what least squares would give wⱼ given the other weights; the lasso pulls it toward zero by α/zⱼ and snaps it to exactly zero if it would cross.

**Coordinate descent** cycles through j = 1, ..., d applying this update, keeping the full residual r = y − Xw up to date so each update costs O(n), until no weight moves more than a tolerance. Because the objective is convex and the non-smooth part is a sum of one-coordinate terms, this converges to the global minimum ([Tseng 2001](#references)).

**When is everything zero?** At w = 0 the partial residual is y itself, so all weights stay zero exactly when |xⱼᵀy|/n ≤ α for every j. The smallest such α is α_max = maxⱼ |xⱼᵀy|/n. A **lasso path** starts at α_max and decreases α, warm-starting each fit from the previous one; features enter the model one or a few at a time.

**Optimality conditions.** Let gⱼ = xⱼᵀ(y − Xw)/n, the (uncentred) covariance of feature j with the final residual. w minimizes the lasso objective exactly when

```text
gⱼ = α · sign(wⱼ)   for every j with wⱼ ≠ 0
|gⱼ| ≤ α            for every j with wⱼ = 0
```

These are the Karush–Kuhn–Tucker (KKT) conditions ([2.16](../../02-math-foundations/16-convexity-and-constrained-optimization/README.md)) for this problem, and they make a cheap certificate: you can check any claimed solution without trusting the solver.

### Elastic net

The lasso has two weaknesses: with d > n it selects at most n features, and from a group of highly correlated features it tends to pick one arbitrarily. The elastic net adds a ridge term. In scikit-learn's scaling, with mixing parameter ρ = `l1_ratio`,

```text
J(w) = (1/(2n)) ‖y − Xw‖² + α ρ ‖w‖₁ + (α (1 − ρ) / 2) ‖w‖²
```

The coordinate update becomes wⱼ = S(ρⱼ, αρ) / (zⱼ + α(1 − ρ)): soft-threshold, then shrink. ρ = 1 is the lasso; ρ = 0 is ridge, in this scaling. Comparing with `Ridge`'s objective (multiply by 2n): `ElasticNet(alpha=a, l1_ratio=0)` solves the same problem as `Ridge(alpha=n * a)`.

| Estimator (scikit-learn) | Objective | Notes |
| --- | --- | --- |
| `Ridge(alpha)` | ‖y − Xw‖² + α‖w‖² | no 1/n: the right α grows with n |
| `Lasso(alpha)` | (1/2n)‖y − Xw‖² + α‖w‖₁ | |
| `ElasticNet(alpha, l1_ratio)` | (1/2n)‖y − Xw‖² + αρ‖w‖₁ + ½α(1 − ρ)‖w‖² | ρ = l1_ratio |
| `LogisticRegression(C)` | C · Σ log-loss + ½‖w‖² (L2 case) | C = 1/strength; see [6.5](../05-logistic-regression/README.md) |

## Build it

The code is in [`src/regularization_scratch.py`](src/regularization_scratch.py). We use the diabetes data from 6.2, standardized.

### Step 1: ridge shrinks, and calms s1 and s2

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from regularization_scratch import ridge_closed_form, ridge_svd

data = load_diabetes()
X = StandardScaler().fit_transform(data.data)
y = data.target
n = len(y)
print("features:", data.feature_names)
for alpha in [0, 1, 10, 100, 1000]:
    w, b = ridge_closed_form(X, y, alpha)
    print(f"alpha={alpha:>5}: s1={w[4]:>6.1f} s2={w[5]:>6.1f} bmi={w[2]:>5.1f}  ||w||={np.linalg.norm(w):5.1f}")
```

```text
features: ['age', 'sex', 'bmi', 'bp', 's1', 's2', 's3', 's4', 's5', 's6']
alpha=    0: s1= -37.7 s2=  22.7 bmi= 24.7  ||w||= 65.5
alpha=    1: s1= -30.1 s2=  16.7 bmi= 24.8  ||w||= 57.5
alpha=   10: s1= -11.3 s2=   1.8 bmi= 24.6  ||w||= 42.6
alpha=  100: s1=  -2.1 s2=  -3.7 bmi= 21.4  ||w||= 34.8
alpha= 1000: s1=   1.1 s2=   0.0 bmi=  9.9  ||w||= 17.4
```

(The coefficients are smaller than in 6.2 because the features now have standard deviation 1 instead of 1/√442.) Look at the columns. BMI, a strong and fairly independent predictor, keeps its weight up to α = 100. The s1/s2 tug-of-war (−37.7 against +22.7) unwinds fast: by α = 10, s2 is near zero and s1 has lost two thirds of its size, while BMI has not moved. Ridge shrinks the poorly determined directions first, as the SVD factors below show.

The SVD form gives the same weights and lets us look at the shrink factors themselves.

```python
w_a, _ = ridge_closed_form(X, y, 10)
w_b, _ = ridge_svd(X, y, 10)
print("closed form and SVD agree:", np.allclose(w_a, w_b, atol=1e-10))
_, d, _ = np.linalg.svd(X - X.mean(0), full_matrices=False)
print("singular values:", d.round(1))
print("shrink factors at alpha=10:", (d**2 / (d**2 + 10)).round(3))
```

```text
closed form and SVD agree: True
singular values: [42.2 25.7 23.1 20.6 17.1 16.3 15.4 13.8  5.9  1.9]
shrink factors at alpha=10: [0.994 0.985 0.982 0.977 0.967 0.964 0.96  0.95  0.776 0.275]
```

Eight directions keep 95% or more of their least-squares fit, the ninth keeps 78%, and the last one, with singular value 1.9, keeps 27%. The last right singular vector is about −0.71·s1 + 0.56·s2 + 0.32·s3 + 0.26·s5: total cholesterol (s1) against its parts, LDL (s2), HDL (s3), and a triglyceride measure (s5). Those four are almost linearly dependent, the data barely vary along that combination, and least squares put its large opposite-sign weights there.

### Step 2: soft thresholding

```python
from regularization_scratch import soft_threshold

z = np.array([-3.0, -1.0, -0.5, 0.0, 0.4, 1.0, 2.5])
print(soft_threshold(z, 1.0))
```

```text
[-2.  -0.  -0.   0.   0.   0.   1.5]
```

Everything within 1 of zero becomes zero; everything else moves 1 toward zero. (NumPy prints −0 for values like sign(−0.5) · 0; they are equal to 0.)

### Step 3: the lasso by coordinate descent

```python
from regularization_scratch import lasso_alpha_max, lasso_cd, lasso_kkt_violation

print(f"alpha_max = {lasso_alpha_max(X, y):.2f}")
for alpha in [0.1, 1, 5, 10, 20, 50]:
    w, b, sweeps = lasso_cd(X, y, alpha)
    kept = [data.feature_names[j] for j in np.flatnonzero(w)]
    print(f"alpha={alpha:>4}: {len(kept):>2} nonzero {kept}, sweeps={sweeps}, "
          f"KKT ok: {lasso_kkt_violation(X, y, w, alpha) < 1e-8}")
```

```text
alpha_max = 45.16
alpha= 0.1:  9 nonzero ['age', 'sex', 'bmi', 'bp', 's1', 's2', 's4', 's5', 's6'], sweeps=556, KKT ok: True
alpha=   1:  7 nonzero ['sex', 'bmi', 'bp', 's1', 's3', 's5', 's6'], sweeps=42, KKT ok: True
alpha=   5:  5 nonzero ['sex', 'bmi', 'bp', 's3', 's5'], sweeps=29, KKT ok: True
alpha=  10:  4 nonzero ['bmi', 'bp', 's3', 's5'], sweeps=25, KKT ok: True
alpha=  20:  3 nonzero ['bmi', 'bp', 's5'], sweeps=21, KKT ok: True
alpha=  50:  0 nonzero [], sweeps=1, KKT ok: True
```

As α grows the model keeps fewer features. The last survivors are BMI, blood pressure, and s5 (a triglyceride measure), which are also the three features most correlated with y on their own. Above α_max = 45.16, nothing survives. The KKT check confirms every solution independently of the solver. Note that at α = 1 the lasso keeps s1 but drops s2: from a correlated pair it picks one.

Coordinate descent needs more sweeps for small α, where many weights are nonzero and correlated features pass the residual back and forth between them.

### Step 4: the path

```python
from regularization_scratch import lasso_path

alphas = np.geomspace(40, 0.01, 40)
path = lasso_path(X, y, alphas)
entered = []
for wv in path:
    for j in np.flatnonzero(wv):
        if data.feature_names[j] not in entered:
            entered.append(data.feature_names[j])
print("order in which features enter:", entered)
```

```text
order in which features enter: ['bmi', 's5', 'bp', 's3', 'sex', 's6', 's1', 's4', 's2', 'age']
```

This ordering is a rough ranking of how much each feature adds given the ones already in. BMI and s5 first; age last, which matches its near-zero weight in every fit so far.

### Step 5: when does each penalty win?

A setting where regularization is not optional: n = 50 rows, d = 100 features, so least squares has infinitely many exact fits (we take the minimum-norm one). We try two truths: **sparse** (5 nonzero weights) and **dense** (all 100 weights small and nonzero). The noise variance is 1, so 1.0 is the best possible test MSE.

```python
def make_problem(kind, seed=0, n=50, d=100):
    rng = np.random.default_rng(seed)
    if kind == "sparse":
        w = np.zeros(d)
        w[:5] = [3, -2, 1.5, 1, -1]
    else:
        w = rng.normal(0, 0.3, d)
    X_tr = rng.normal(size=(n, d))
    y_tr = X_tr @ w + rng.normal(0, 1, n)
    X_te = rng.normal(size=(2000, d))
    y_te = X_te @ w + rng.normal(0, 1, 2000)
    return X_tr, y_tr, X_te, y_te

def test_mse(w, b, X_te, y_te):
    return np.mean((y_te - X_te @ w - b) ** 2)

for kind in ("sparse", "dense"):
    X_tr, y_tr, X_te, y_te = make_problem(kind)
    Xc = X_tr - X_tr.mean(0)
    w_ls = np.linalg.pinv(Xc) @ (y_tr - y_tr.mean())
    row = [f"least squares {test_mse(w_ls, y_tr.mean() - X_tr.mean(0) @ w_ls, X_te, y_te):5.2f}"]
    for a in (1, 10, 100):
        row.append(f"ridge {a}: {test_mse(*ridge_closed_form(X_tr, y_tr, a), X_te, y_te):5.2f}")
    for a in (0.03, 0.1, 0.3):
        w, b, _ = lasso_cd(X_tr, y_tr, a)
        row.append(f"lasso {a}: {test_mse(w, b, X_te, y_te):5.2f}")
    print(f"{kind:>6}:", " | ".join(row))
```

```text
sparse: least squares 12.31 | ridge 1: 12.27 | ridge 10: 12.48 | ridge 100: 14.58 | lasso 0.03:  2.72 | lasso 0.1:  2.21 | lasso 0.3:  2.91
 dense: least squares  6.24 | ridge 1:  6.19 | ridge 10:  5.95 | ridge 100:  6.51 | lasso 0.03:  8.74 | lasso 0.1:  8.26 | lasso 0.3:  8.58
```

With a sparse truth the lasso cuts the test error from 12.3 to 2.2, because it finds the five real features and discards most of the other 95. Ridge cannot discard anything and barely helps. With a dense truth the lasso's assumption is wrong and it is worse than plain (minimum-norm) least squares, while ridge gives a modest gain. Neither penalty is better in general; which one wins depends on the truth, and in practice you let cross-validation decide, or use the elastic net to hedge.

## Use it

scikit-learn's estimators solve the same problems. To compare coefficients to many digits, ask its coordinate descent for a tight tolerance (its default `tol=1e-4` is meant for practical use, not for matching).

```python
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from regularization_scratch import elastic_net_cd

for alpha in (1, 10, 100):
    sk = Ridge(alpha=alpha).fit(X, y)
    w, b = ridge_closed_form(X, y, alpha)
    print(f"Ridge({alpha}): max |coef diff| < 1e-9: {np.abs(sk.coef_ - w).max() < 1e-9}, "
          f"intercept diff < 1e-9: {abs(sk.intercept_ - b) < 1e-9}")

for alpha in (0.1, 1, 10):
    sk = Lasso(alpha=alpha, tol=1e-12, max_iter=100_000).fit(X, y)
    w, b, _ = lasso_cd(X, y, alpha)
    print(f"Lasso({alpha}): max |coef diff| < 1e-8: {np.abs(sk.coef_ - w).max() < 1e-8}, "
          f"same zeros: {np.array_equal(sk.coef_ == 0, w == 0)}")

sk = ElasticNet(alpha=1.0, l1_ratio=0.5, tol=1e-12, max_iter=100_000).fit(X, y)
w, b, _ = elastic_net_cd(X, y, 1.0, l1_ratio=0.5)
print("ElasticNet(1, 0.5): max |coef diff| < 1e-8:", np.abs(sk.coef_ - w).max() < 1e-8)

# The scaling trap: ElasticNet with l1_ratio=0 is Ridge with alpha multiplied by n.
w_en, _, _ = elastic_net_cd(X, y, 0.1, l1_ratio=0.0)
print("ElasticNet(0.1, l1_ratio=0) == Ridge(0.1 * n):",
      np.allclose(w_en, Ridge(alpha=0.1 * n).fit(X, y).coef_, atol=1e-8),
      "| == Ridge(0.1):", np.allclose(w_en, Ridge(alpha=0.1).fit(X, y).coef_, atol=1e-2))
```

```text
Ridge(1): max |coef diff| < 1e-9: True, intercept diff < 1e-9: True
Ridge(10): max |coef diff| < 1e-9: True, intercept diff < 1e-9: True
Ridge(100): max |coef diff| < 1e-9: True, intercept diff < 1e-9: True
Lasso(0.1): max |coef diff| < 1e-8: True, same zeros: True
Lasso(1): max |coef diff| < 1e-8: True, same zeros: True
Lasso(10): max |coef diff| < 1e-8: True, same zeros: True
ElasticNet(1, 0.5): max |coef diff| < 1e-8: True
ElasticNet(0.1, l1_ratio=0) == Ridge(0.1 * n): True | == Ridge(0.1): False
```

Every coefficient matches, including which ones are exactly zero. The last line is the trap from the table: the same number α means different penalties in `Ridge` and `ElasticNet`, by a factor of n = 442.

In real work you choose α by cross-validation ([6.7](../07-cross-validation-and-tuning/README.md)). `RidgeCV`, `LassoCV`, and `ElasticNetCV` do it efficiently (the last two compute a warm-started path per fold, as in Step 4):

```python
from sklearn.linear_model import LassoCV

X_tr, y_tr, X_te, y_te = make_problem("sparse")
cv_model = LassoCV(cv=5, random_state=0).fit(X_tr, y_tr)
print(f"alpha chosen by 5-fold CV: {cv_model.alpha_:.3f}, nonzero: {(cv_model.coef_ != 0).sum()}, "
      f"test MSE: {np.mean((y_te - cv_model.predict(X_te)) ** 2):.2f}")
```

```text
alpha chosen by 5-fold CV: 0.111, nonzero: 23, test MSE: 2.20
```

Cross-validation lands on about the best α from our manual grid. It keeps 23 features, 18 of them false positives with tiny weights: the lasso tuned for prediction tends to over-select. If you need the selected set itself to be right, look at stability selection or the relaxed lasso.

## Common mistakes

- **Not standardizing.** Penalties compare weights across features, which only makes sense if the features share a scale. Put `StandardScaler` in a pipeline before the model.
- **Penalizing the intercept.** Your own implementation must centre the data or leave the intercept out of the penalty; otherwise shifting y by a constant changes the fitted slopes.
- **Copying α between libraries or estimators.** `Ridge` has no 1/n, `Lasso` and `ElasticNet` have 1/(2n), glmnet in R also uses 1/(2n) but standardizes internally, `LogisticRegression` uses C = 1/strength. Write the objective down before reusing a number.
- **Reading lasso zeros as "irrelevant".** With correlated features the lasso keeps one of a group and zeros the rest (s1 kept, s2 dropped). A zero means "not needed given the others", not "unrelated to y".
- **Trusting default tolerances when comparing.** scikit-learn's `tol=1e-4` stops early by design; differences in the third digit between two solvers usually mean one stopped early, not a bug.

## Summary

- Ridge minimizes ‖y − Xw‖² + α‖w‖² with solution (XᵀX + αI)⁻¹Xᵀy; it always exists and shrinks each principal direction by dⱼ²/(dⱼ² + α).
- The lasso minimizes (1/2n)‖y − Xw‖² + α‖w‖₁; coordinate descent applies wⱼ = S(ρⱼ, α)/zⱼ with the soft-thresholding operator S, producing exact zeros.
- All lasso weights are zero for α ≥ α_max = max|xⱼᵀy|/n; the KKT conditions |gⱼ| ≤ α (zeros) and gⱼ = α·sign(wⱼ) (nonzeros) certify a solution.
- The elastic net mixes both, keeping groups of correlated features together; with l1_ratio = 0 it equals `Ridge` with α multiplied by n.
- Standardize features, never penalize the intercept, and pick α by cross-validation. Lasso wins when the truth is sparse, ridge when it is dense.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hoerl, A. E., Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society, Series B*, 58(1), 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x
- Zou, H., Hastie, T. (2005). Regularization and variable selection via the elastic net. *Journal of the Royal Statistical Society, Series B*, 67(2), 301–320. https://doi.org/10.1111/j.1467-9868.2005.00503.x
- Friedman, J., Hastie, T., Höfling, H., Tibshirani, R. (2007). Pathwise coordinate optimization. *The Annals of Applied Statistics*, 1(2), 302–332. https://doi.org/10.1214/07-AOAS131
- Friedman, J., Hastie, T., Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate descent. *Journal of Statistical Software*, 33(1), 1–22. https://doi.org/10.18637/jss.v033.i01
- Tseng, P. (2001). Convergence of a block coordinate descent method for nondifferentiable minimization. *Journal of Optimization Theory and Applications*, 109(3), 475–494. https://doi.org/10.1023/A:1017501703105
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 6.2, "Shrinkage Methods".
- scikit-learn developers. Linear models, user guide (objective functions of `Ridge`, `Lasso`, `ElasticNet`). https://scikit-learn.org/stable/modules/linear_model.html
