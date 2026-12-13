# 6.2 Linear regression

> Track: **Core** · Time: ~90 min · Prerequisites: [6.1 What learning from data means](../01-what-is-learning/README.md), [2.6 Norms, inner products, and projections](../../02-math-foundations/06-norms-inner-products-projections/README.md), [2.10 Partial derivatives and gradients](../../02-math-foundations/10-partial-derivatives-and-gradients/README.md), [2.15 Optimization and gradient descent](../../02-math-foundations/15-gradient-descent/README.md)
>
> You will be able to: derive the least-squares solution and the gradient of the mean squared error, solve it three ways (normal equations, QR, SVD) and with gradient descent, explain when each one loses accuracy, and match scikit-learn's `LinearRegression` to about ten significant digits.

**Origin.** Adrien-Marie Legendre published the method of least squares in 1805, in an appendix on fitting comet orbits; Carl Friedrich Gauss published it in 1809 and said he had used it since 1795, which started a priority dispute ([Stigler 1981](#references)). The word "regression" comes from Francis Galton's 1886 study of heights, where children of tall parents were on average less tall than their parents: "regression towards mediocrity" ([Galton 1886](#references)).

## Why this matters

Linear regression is the model every other model is compared against, the last layer of most neural networks, and the building block of ridge, lasso, logistic regression, and generalized linear models. It is also the one model where you can see every moving part: a loss, its gradient, a closed-form optimum, an iterative optimizer, and the numerical traps of both. People who learn gradient descent only on neural networks often never find out that a badly scaled feature can slow it down by a factor of 10,000, or that the textbook formula (XᵀX)⁻¹Xᵀy can throw away half your digits. Both are easy to see here.

## Intuition

Three points: (0, 1), (1, 3), (2, 4). No straight line goes through all three. For any line ŷ = w₀ + w₁x, each point has a **residual** y − ŷ, the vertical gap between the point and the line. Least squares picks the line that makes the sum of squared residuals as small as possible.

Squaring does two things: it makes positive and negative gaps both count, and it punishes one big miss more than two small ones. It also makes the loss a smooth bowl in (w₀, w₁), so calculus finds the bottom in one step.

For one input there is a short formula: the slope is the covariance of x and y divided by the variance of x, and the line passes through the point of means (x̄, ȳ). Here x̄ = 1 and ȳ = 8/3, so

```text
slope     = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)²
          = [(−1)(−5/3) + 0·(1/3) + (1)(4/3)] / [1 + 0 + 1]  =  3 / 2
intercept = ȳ − slope · x̄ = 8/3 − 3/2 = 7/6 ≈ 1.167
```

The rest of the chapter does the same thing with matrices, which handles any number of inputs at once.

## The idea, precisely

**Model.** With d input features x = (x₁, ..., x_d), linear regression predicts

```text
ŷ = w₀ + w₁x₁ + ... + w_d x_d
```

Put the n training inputs in the rows of a matrix and prepend a column of ones, giving the **design matrix** X of shape n × (d+1). Then all n predictions are ŷ = Xw with w = (w₀, ..., w_d). "Linear" means linear in w: columns such as x², log x, or x₁x₂ are allowed, so polynomial regression is linear regression on extra columns. In the code below, `X_raw` holds the features without the ones column and `X` is the design matrix.

**Loss.** The mean squared error

```text
L(w) = (1/n) ‖y − Xw‖² = (1/n) Σᵢ (yᵢ − aᵢᵀw)²
```

where aᵢᵀ is row i of X.

**The gradient, derived.** Expand the squared norm:

```text
‖y − Xw‖² = (y − Xw)ᵀ(y − Xw) = yᵀy − 2 wᵀXᵀy + wᵀXᵀX w
```

Two vector-calculus facts (from [2.10](../../02-math-foundations/10-partial-derivatives-and-gradients/README.md)): the gradient of wᵀb is b, and the gradient of wᵀMw is 2Mw when M is symmetric. XᵀX is symmetric, so

```text
∇L(w) = (1/n)(−2Xᵀy + 2XᵀX w) = (2/n) Xᵀ(Xw − y)
```

Read it as: residuals Xw − y, each multiplied by its row's features and averaged. If you prefer coordinates, ∂L/∂wⱼ = (2/n) Σᵢ (aᵢᵀw − yᵢ) aᵢⱼ by the chain rule on each squared term, which is the same thing.

**The normal equations.** At the minimum the gradient is zero:

```text
XᵀX w = Xᵀy
```

These are the **normal equations**. The Hessian (matrix of second derivatives) is (2/n)XᵀX, and vᵀXᵀXv = ‖Xv‖² ≥ 0 for every v, so the loss is convex and every solution of the normal equations is a global minimum. If the columns of X are linearly independent (X has full column rank), XᵀX is invertible and the solution is unique: ŵ = (XᵀX)⁻¹Xᵀy. If one column is a combination of others (say, a temperature in both °C and °F), there are infinitely many solutions with the same fitted values.

**Geometry.** Rewrite the normal equations as Xᵀ(y − Xŵ) = 0: the residual vector is orthogonal to every column of X. So Xŵ is the **orthogonal projection** of y onto the column space of X, the closest point to y among all vectors of the form Xw ([2.6](../../02-math-foundations/06-norms-inner-products-projections/README.md)). One consequence: with an intercept column, the residuals sum to zero.

**Three exact solvers.** They give the same answer in exact arithmetic and different answers in floating point.

| Solver | Computes | Cost for n × d | Accuracy |
| --- | --- | --- | --- |
| Normal equations | solve (XᵀX)w = Xᵀy | n·d² + d³ | loses accuracy like κ(X)² |
| QR | X = QR, then solve Rw = Qᵀy by back substitution | about 2n·d² | loses accuracy like κ(X) |
| SVD (`lstsq`) | X = UΣVᵀ, w = VΣ⁺Uᵀy | a few times QR | like QR, and handles rank-deficient X |

The accuracy column describes problems with a small residual, like Step 4 below. With a large residual every method picks up an extra κ² term, but QR and the SVD remain backward stable and are never worse than the normal equations.

Here κ(X) is the **condition number**, the ratio of X's largest to smallest singular value ([2.8](../../02-math-foundations/08-singular-value-decomposition/README.md)). Roughly, solving a system with condition number κ in double precision (about 16 significant digits) leaves about 16 − log₁₀κ correct digits. Forming XᵀX squares the condition number, because the singular values of XᵀX are the squares of those of X. QR avoids that: Q has orthonormal columns, so QᵀQ = I, and substituting X = QR into the normal equations gives RᵀR w = RᵀQᵀy, that is R w = Qᵀy, without ever forming XᵀX.

**Gradient descent.** Start anywhere and repeat w ← w − η∇L(w) with learning rate η. Because L is a quadratic with Hessian H = (2/n)XᵀX, the error after each step is multiplied by the matrix I − ηH. The iteration converges exactly when every eigenvalue of I − ηH lies strictly between −1 and 1, which means 0 < η < 2/λ_max(H). Even at the best learning rate, the slowest direction shrinks per step by a factor of about 1 − 2/κ(H), where κ(H) = λ_max/λ_min. With κ(H) = 10⁶, you need millions of steps. Features on different scales (metres and millimetres, counts and fractions) make κ(H) huge; standardizing each feature to mean 0 and standard deviation 1 usually brings it down. Correlated features keep it high even after scaling.

Why bother with gradient descent when a closed form exists? For n in the millions and d in the thousands, or when data arrive in a stream, a few passes of (stochastic) gradient descent are cheaper than an exact solve. And for nearly every model after this one there is no closed form.

**Goodness of fit.** The **coefficient of determination** compares the model with predicting the mean:

```text
R² = 1 − SS_res / SS_tot,   SS_res = Σ(yᵢ − ŷᵢ)²,   SS_tot = Σ(yᵢ − ȳ)²
```

R² = 1 is a perfect fit, R² = 0 is no better than the mean. On training data with an intercept R² lies in [0, 1]; on test data it can be negative.

**Statistical assumptions.** Fitting needs none of them; trusting the coefficients does. If y = Xw + ε with errors that have mean zero, constant variance, and no correlation, the Gauss–Markov theorem says least squares has the smallest variance among unbiased linear estimators. Standard errors, confidence intervals, and p-values for the coefficients are in [3.12 Statistical inference for regression](../../03-probability-and-statistics/12-regression-inference/README.md).

## Build it

The code is in [`src/linreg_scratch.py`](src/linreg_scratch.py).

### Step 1: the worked example

```python
import numpy as np
from linreg_scratch import add_intercept, fit_normal_equations

X = add_intercept(np.array([0.0, 1.0, 2.0]))     # columns: [1, x]
y = np.array([1.0, 3.0, 4.0])
w = fit_normal_equations(X, y)
print("w0, w1 =", w.round(4))
r = y - X @ w
print("residuals:", r.round(4), "  max |X^T r| < 1e-12:", np.abs(X.T @ r).max() < 1e-12)
```

```text
w0, w1 = [1.1667 1.5   ]
residuals: [-0.1667  0.3333 -0.1667]   max |X^T r| < 1e-12: True
```

The intercept 7/6 and slope 3/2 match the hand calculation, and the residuals are orthogonal to both columns, as the geometry promised.

### Step 2: check the gradient numerically

A derived gradient is a claim; a finite-difference check tests it. Nudge each weight by ±h and measure the change in the loss: (L(w + h·eⱼ) − L(w − h·eⱼ)) / 2h ≈ ∂L/∂wⱼ. We use the diabetes data that ships with scikit-learn: 442 patients, 10 mean-centred, rescaled baseline measurements (age, sex, BMI, blood pressure, and six blood serum values), and a measure of disease progression one year later.

```python
from sklearn.datasets import load_diabetes
from linreg_scratch import mse_gradient, mse_loss

X_raw, y = load_diabetes(return_X_y=True)
X = add_intercept(X_raw)
w = np.random.default_rng(0).normal(size=X.shape[1])    # any point will do

h = 1e-6
numeric = np.array([(mse_loss(X, y, w + h * e) - mse_loss(X, y, w - h * e)) / (2 * h)
                    for e in np.eye(len(w))])
analytic = mse_gradient(X, y, w)
rel_err = np.abs(numeric - analytic).max() / np.abs(analytic).max()
print(f"max relative difference: {rel_err:.0e}")
```

```text
max relative difference: 2e-08
```

### Step 3: three exact solvers

```python
from linreg_scratch import fit_lstsq, fit_qr, r2_score_scratch

solvers = {"normal": fit_normal_equations, "qr": fit_qr, "lstsq": fit_lstsq}
fits = {name: f(X, y) for name, f in solvers.items()}
for name, w in fits.items():
    print(f"{name:>6}: w[:4] = {w[:4].round(3)}, R^2 = {r2_score_scratch(y, X @ w):.4f}")
gap = max(np.abs(w - fits["qr"]).max() for w in fits.values())
print("all solvers agree to 1e-8:", gap < 1e-8)
print(f"cond(X) = {np.linalg.cond(X):.0f}, cond(X^T X) = {np.linalg.cond(X.T @ X):.0f}")
```

```text
normal: w[:4] = [ 152.133  -10.01  -239.816  519.846], R^2 = 0.5177
    qr: w[:4] = [ 152.133  -10.01  -239.816  519.846], R^2 = 0.5177
 lstsq: w[:4] = [ 152.133  -10.01  -239.816  519.846], R^2 = 0.5177
all solvers agree to 1e-8: True
cond(X) = 227, cond(X^T X) = 51631
```

The model explains about 52% of the variance of disease progression. With κ(X) = 227, even the squared condition number leaves more than ten good digits, so all three solvers agree.

### Step 4: when the normal equations fail

Polynomial columns 1, x, x², ..., x¹⁰ on [0, 1] are nearly parallel (x⁹ and x¹⁰ look alike), so the design matrix is badly conditioned. We build y from known weights (all ones) with no noise, so the exact answer is known.

```python
x = np.linspace(0, 1, 50)
V = np.vander(x, 11, increasing=True)        # columns x^0 ... x^10
w_true = np.ones(11)
y_exact = V @ w_true

print(f"cond(V) = {np.linalg.cond(V):.1e}, cond(V^T V) = {np.linalg.cond(V.T @ V):.1e}")
for name, f in solvers.items():
    w_hat = f(V, y_exact)
    print(f"{name:>6}: relative error {np.linalg.norm(w_hat - w_true) / np.linalg.norm(w_true):.1e}")
```

```text
cond(V) = 2.0e+07, cond(V^T V) = 4.1e+14
normal: relative error 1.0e-03
    qr: relative error 5.3e-10
 lstsq: relative error 5.5e-10
```

The rule of thumb predicts it: κ ≈ 10⁷ leaves QR about 9 correct digits, while κ² ≈ 10¹⁴ leaves the normal equations about 2 or 3. Six or seven digits were lost just by forming VᵀV. This is why libraries never invert XᵀX.

### Step 5: gradient descent and feature scaling

Simulated house prices: size in square metres (around 100 ± 30) and number of rooms (around 3 ± 1). The two columns differ in scale by a factor of 30, and the intercept column is all ones.

```python
from linreg_scratch import fit_gradient_descent, max_stable_learning_rate

rng = np.random.default_rng(0)
n = 200
size = rng.normal(100, 30, n)
rooms = rng.normal(3, 1, n)
price = 50 + 2.0 * size + 10 * rooms + rng.normal(0, 20, n)
X_house = np.column_stack([size, rooms])

for name, Xs in [("raw", X_house), ("standardized", (X_house - X_house.mean(0)) / X_house.std(0))]:
    X_h = add_intercept(Xs)
    eig = np.linalg.eigvalsh(2 / n * X_h.T @ X_h)
    best = mse_loss(X_h, price, fit_qr(X_h, price))
    lr = 0.9 * max_stable_learning_rate(X_h)
    _, hist = fit_gradient_descent(X_h, price, lr, n_iter=100_000)
    steps = next((i for i, l in enumerate(hist) if l - best < 1e-6 * best), None)
    print(f"{name:>12}: kappa(H) = {eig.max() / eig.min():>8.3g}, lr = {lr:.1e}, "
          f"steps to within 1e-6 (relative) of the optimum: {steps}")
```

```text
         raw: kappa(H) = 2.51e+05, lr = 8.2e-05, steps to within 1e-6 (relative) of the optimum: None
standardized: kappa(H) =     1.14, lr = 8.5e-01, steps to within 1e-6 (relative) of the optimum: 34
```

Same data, same model, same algorithm. On raw features 100,000 steps are not enough; after standardizing, 34 steps are. The learning rate cannot fix it: it is already as large as stability allows, set by the steepest direction, while progress is limited by the flattest one.

Now step across the stability limit 2/λ_max:

```python
X_s = add_intercept((X_house - X_house.mean(0)) / X_house.std(0))
lr_max = max_stable_learning_rate(X_s)
for factor in (0.5, 0.99, 1.01):
    _, hist = fit_gradient_descent(X_s, price, factor * lr_max, n_iter=200)
    print(f"lr = {factor:.2f} x limit: loss after 0, 10, 200 steps = "
          f"{hist[0]:.0f}, {hist[10]:.0f}, {hist[-1]:.0f}")
```

```text
lr = 0.50 x limit: loss after 0, 10, 200 steps = 82391, 397, 397
lr = 0.99 x limit: loss after 0, 10, 200 steps = 82391, 4986, 397
lr = 1.01 x limit: loss after 0, 10, 200 steps = 82391, 11095, 3307957
```

Just below the limit the iterates overshoot back and forth across the valley but still converge; just above it they overshoot further every step and the loss explodes. Since κ(H) is close to 1 here, η = 1/λ_max (half the limit) lands almost on the optimum at once.

`LinearRegressionScratch(method="gd")` packages this: it standardizes, runs gradient descent, and converts the weights back to the original units (wⱼ = vⱼ / sⱼ for each feature's standard deviation sⱼ, and w₀ = v₀ − Σ wⱼ mⱼ for its mean mⱼ).



### Step 6: weighted least squares

Ordinary least squares treats every row as equally trustworthy and equally important. Two common situations break that. In the first, the noise is larger for some rows than for others (**heteroscedasticity**: expensive houses vary more in price than cheap ones). In the second, a row stands for many identical observations (a table of counts, or an aggregated log). **Weighted least squares** gives row i a weight wᵢ and minimises

```text
Σ wᵢ (yᵢ − xᵢᵀβ)²      which has the solution      β = (XᵀWX)⁻¹ XᵀW y,   W = diag(w)
```

The derivation is Step 3 with one change: the gradient is −2 XᵀW(y − Xβ), and setting it to zero gives the weighted normal equations. Two choices of weight matter in practice:

- **Inverse-variance weights**, wᵢ = 1/σᵢ². A noisy row counts for less. By the Gauss-Markov argument this is the best linear unbiased estimator when the σᵢ are known, so its coefficients vary less from sample to sample than OLS.
- **Frequency weights**, wᵢ = the number of times row i occurred. The fit is then *identical* to ordinary least squares on the expanded data, with every row repeated that many times.

Multiplying every weight by the same constant changes nothing, because the constant cancels in β. Scaling each row by √wᵢ turns the problem back into ordinary least squares, which is how a numerically careful solver does it.

```python
from sklearn.linear_model import LinearRegression
from wls_scratch import expand_by_frequency, fit_wls, fit_wls_rowscale
import statsmodels.api as sm

rng_w = np.random.default_rng(0)
n_w = 60
x_w = rng_w.uniform(1, 10, n_w)
Xw = np.column_stack([np.ones(n_w), x_w])
sd_w = 0.3 * x_w ** 1.5                    # the noise grows with x
yw = 1 + 2 * x_w + rng_w.normal(0, 1, n_w) * sd_w
ww = 1 / sd_w ** 2

b_ols = np.linalg.lstsq(Xw, yw, rcond=None)[0]
b_wls = fit_wls(Xw, yw, ww)
sk_w = LinearRegression().fit(Xw[:, 1:], yw, sample_weight=ww)
print("OLS    :", b_ols.round(3))
print("WLS    :", b_wls.round(3))
print("sklearn sample_weight matches:", np.allclose(b_wls, np.r_[sk_w.intercept_, sk_w.coef_]))
print("statsmodels WLS matches      :", np.allclose(b_wls, sm.WLS(yw, Xw, weights=ww).fit().params))
print("row-scaling matches          :", np.allclose(b_wls, fit_wls_rowscale(Xw, yw, ww)))

# frequency weights = repeated rows
cnt = rng_w.integers(1, 6, n_w)
Xd, yd = expand_by_frequency(Xw, yw, cnt)
print("frequency weights equal duplicated rows:",
      np.allclose(fit_wls(Xw, yw, cnt), np.linalg.lstsq(Xd, yd, rcond=None)[0]), f"({len(yd)} rows)")

# how much better is the slope, over many fresh samples?
slopes_ols, slopes_wls = [], []
for _ in range(2000):
    y_new = 1 + 2 * x_w + rng_w.normal(0, 1, n_w) * sd_w
    slopes_ols.append(np.linalg.lstsq(Xw, y_new, rcond=None)[0][1])
    slopes_wls.append(fit_wls(Xw, y_new, ww)[1])
print(f"slope std over 2000 samples: OLS {np.std(slopes_ols):.4f}, WLS {np.std(slopes_wls):.4f}")
```

Expected output:

```text
OLS    : [1.963 1.872]
WLS    : [0.939 2.069]
sklearn sample_weight matches: True
statsmodels WLS matches      : True
row-scaling matches          : True
frequency weights equal duplicated rows: True (186 rows)
slope std over 2000 samples: OLS 0.2660, WLS 0.1359
```

Both estimators are unbiased (the true slope is 2), but the weighted one has about half the spread. The catch is that real weights are unknown: you estimate the variance pattern (for example by regressing the squared residuals on x) and plug it in, or you keep OLS and report heteroscedasticity-robust standard errors, which [3.12](../../03-probability-and-statistics/12-regression-inference/README.md) and [3.18](../../03-probability-and-statistics/18-regression-diagnostics/README.md) cover. In scikit-learn the weights go in as `fit(X, y, sample_weight=w)`; in statsmodels, `sm.WLS(y, X, weights=w)`. Note the two libraries mean the same thing by "weight" here, a multiplier on the squared error.

## Use it

scikit-learn's `LinearRegression` solves the same least-squares problem (it centres the data and calls an SVD-based solver from SciPy).

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from linreg_scratch import LinearRegressionScratch

sk = LinearRegression().fit(X_raw, y)
print("sklearn coef:", sk.coef_.round(1))
for method in ("normal", "qr", "lstsq", "gd"):
    ours = LinearRegressionScratch(method, n_iter=20_000).fit(X_raw, y)
    diff = np.abs(ours.coef_ - sk.coef_).max()
    print(f"{method:>6}: max |coef diff| < 1e-8: {diff < 1e-8}, "
          f"R^2 = {r2_score_scratch(y, ours.predict(X_raw)):.6f}")
print(f"sklearn R^2 = {r2_score(y, sk.predict(X_raw)):.6f}")
gd = LinearRegressionScratch("gd", n_iter=20_000).fit(X_raw, y)
print("gradient descent steps used:", len(gd.loss_history_) - 1)
```

```text
sklearn coef: [ -10.  -239.8  519.8  324.4 -792.2  476.7  101.   177.1  751.3   67.6]
normal: max |coef diff| < 1e-8: True, R^2 = 0.517748
    qr: max |coef diff| < 1e-8: True, R^2 = 0.517748
 lstsq: max |coef diff| < 1e-8: True, R^2 = 0.517748
    gd: max |coef diff| < 1e-8: True, R^2 = 0.517748
sklearn R^2 = 0.517748
gradient descent steps used: 7168
```

All four of our versions match scikit-learn, coefficients as large as 792 agreeing to better than 10⁻⁸ (in practice about 10⁻¹² for the exact solvers and 10⁻⁹ for gradient descent, which stops when its gradient is tiny but not zero). Gradient descent needs over 7,000 steps even after standardizing (which `method="gd"` does), because the serum measurements s1 and s2 have correlation about 0.9, which leaves κ(H) about 470. Scaling fixes different units, not correlated features.

The coefficients themselves deserve caution. s1 gets −792 and s2 gets +477, opposite signs for two strongly correlated cholesterol measurements. That is what correlated inputs do to least squares: many very different weight vectors fit almost equally well, so individual weights are unstable. Chapter [6.4](../04-regularization/README.md) fixes this with regularization.

For very large data, `sklearn.linear_model.SGDRegressor` runs stochastic gradient descent on mini-batches of one example (exercise 4 builds the mini-batch version).

## Common mistakes

- **Inverting XᵀX.** `np.linalg.inv(X.T @ X) @ X.T @ y` squares the condition number and is slower. Use `np.linalg.lstsq`, a QR solve, or a library estimator.
- **Forgetting the intercept.** Without a column of ones the line is forced through the origin. scikit-learn adds it for you (`fit_intercept=True`); your own code must add it.
- **Running gradient descent on unscaled features.** The symptom is a loss that falls quickly and then crawls, or diverges as soon as you raise the learning rate. Standardize first, and remember to transform test data with the *training* mean and standard deviation.
- **Reading coefficients as importance.** A coefficient's size depends on the feature's units, and with correlated features individual coefficients are unstable, as s1 and s2 show. Compare standardized coefficients, and prefer the methods in [6.20](../20-interpretability/README.md) for importance.
- **Reporting training R².** Adding any column, even random noise, cannot lower the training R². Report R² on held-out data.

## Summary

- Linear regression predicts ŷ = Xw and minimizes the mean squared error L(w) = (1/n)‖y − Xw‖², a convex quadratic.
- Its gradient is ∇L = (2/n)Xᵀ(Xw − y); setting it to zero gives the normal equations XᵀXw = Xᵀy, and the residual is orthogonal to the columns of X.
- Solve with QR or the SVD, not with (XᵀX)⁻¹: forming XᵀX squares the condition number and can cost half the significant digits.
- Gradient descent converges for 0 < η < 2/λ_max of the Hessian (2/n)XᵀX, at a speed set by its condition number; standardizing features is what makes it fast.
- R² = 1 − SS_res/SS_tot measures fit against the mean; only held-out R² measures generalization.
- Weighted least squares minimises Σ wᵢ(yᵢ − xᵢᵀβ)² and has the closed form β = (XᵀWX)⁻¹XᵀWy. Use inverse-variance weights when the noise differs by row (lower variance than OLS); integer frequency weights are the same as repeating the rows.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Legendre, A.-M. (1805). *Nouvelles méthodes pour la détermination des orbites des comètes*. Paris: Firmin Didot. Appendix "Sur la méthode des moindres quarrés".
- Stigler, S. M. (1981). Gauss and the invention of least squares. *The Annals of Statistics*, 9(3), 465–474. https://doi.org/10.1214/aos/1176345451
- Galton, F. (1886). Regression towards mediocrity in hereditary stature. *Journal of the Anthropological Institute of Great Britain and Ireland*, 15, 246–263. https://doi.org/10.2307/2841583
- Trefethen, L. N., Bau, D. (1997). *Numerical Linear Algebra*. SIAM. Lectures 11 and 18–19 (least squares and its conditioning).
- Efron, B., Hastie, T., Johnstone, I., Tibshirani, R. (2004). Least angle regression. *The Annals of Statistics*, 32(2), 407–499. https://doi.org/10.1214/009053604000000067 (source of the diabetes data set).
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Chapter 3, "Linear Regression".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 4, "Training Models".
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 4, section "Weighted Regression".
