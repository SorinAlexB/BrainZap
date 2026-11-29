# 7.7 Gaussian processes

> Track: **Deep** · Time: ~85 min · Prerequisites: [3.6 The multivariate Gaussian](../../03-probability-and-statistics/06-multivariate-gaussian/README.md), [7.3 Kernels and RKHS](../03-kernels-and-rkhs/README.md), [3.13 Bayesian inference](../../03-probability-and-statistics/13-bayesian-inference/README.md), [6.2 Linear regression](../../06-classical-ml/02-linear-regression/README.md)
>
> You will be able to: explain a Gaussian process as a distribution over functions, derive and implement the posterior mean, variance and log marginal likelihood with a Cholesky factor, fit kernel hyperparameters by maximizing the marginal likelihood with an exact gradient, show that Bayesian linear regression is a GP, and reproduce scikit-learn's `GaussianProcessRegressor` to round-off.

**Origin.** Gaussian process prediction began in geostatistics: Danie Krige estimated ore grades from nearby boreholes in 1951 ([Krige 1951](#references)), and Georges Matheron gave the method its theory and the name *kriging* ([Matheron 1963](#references)). [O'Hagan 1978](#references) used Gaussian process priors for Bayesian curve fitting. In machine learning, [Neal 1996](#references) showed that a Bayesian neural network with one hidden layer becomes a GP as the layer grows infinitely wide, and [Williams and Rasmussen 1996](#references) made GP regression with marginal-likelihood hyperparameter fitting a standard tool. The reference text is [Rasmussen and Williams 2006](#references), freely available online.

## Why this matters

You tune an expensive model: each training run takes an hour, and you can afford twenty runs. After five runs you need to decide where to try next, which means you need a guess of the validation score at untried settings *and* how sure that guess is. Kernel ridge regression ([7.3](../03-kernels-and-rkhs/README.md)) gives the guess but no uncertainty. A Gaussian process gives both, in closed form, from a handful of points. This is the engine of Bayesian optimization of hyperparameters ([Snoek, Larochelle and Adams 2012](#references)). The same model interpolates sensor readings, emulates slow physics simulations, and is the infinite-width limit of neural networks. Its price is a cubic cost in the number of training points, which you must know before you reach for it.

## Intuition

A linear model puts a distribution on a few numbers (the weights). A GP puts a distribution directly on the function. You cannot write down a distribution over all functions, but you never need to: you only ever look at the function at finitely many inputs. A GP says that for any inputs x₁, ..., x_n, the values f(x₁), ..., f(x_n) are jointly Gaussian, with a covariance given by a kernel:

```text
Cov[f(x), f(x')] = k(x, x')
```

With the squared-exponential kernel k(x, x') = exp(−(x − x')²/2), inputs close together get correlation near 1 and inputs far apart get correlation near 0. So a draw from the GP is a function that varies smoothly: nearby values move together, distant values are unrelated.

Now observe f(0) = 0.5. Because f(0.1) is strongly correlated with f(0), its distribution shifts towards 0.5 and narrows. f(5) is nearly uncorrelated with f(0), so it keeps its prior distribution: mean 0, variance 1. Prediction is just conditioning a multivariate Gaussian on the observed coordinates, which you did in [3.6](../../03-probability-and-statistics/06-multivariate-gaussian/README.md). The result is a mean curve that passes near the data and an error band that is thin near the data and wide away from it.

## The idea, precisely

### Definition

A **Gaussian process** is a collection of random variables {f(x) : x ∈ 𝒳}, any finite number of which have a joint Gaussian distribution. It is fully specified by a **mean function** m(x) = E[f(x)] and a **covariance function** (kernel) k(x, x') = Cov[f(x), f(x')]. We write f ~ GP(m, k). The kernel must be positive semi-definite ([7.3](../03-kernels-and-rkhs/README.md)), because every Gram matrix it produces is a covariance matrix. We use m = 0 throughout; subtract the mean of y first if it is far from zero.

The kernel in this chapter is the **squared exponential** (SE, also called RBF):

```text
k(x, x') = sf2 · exp( −||x − x'||² / (2 ell²) )
```

with two hyperparameters: the **length-scale** ell (how far apart two inputs must be before their function values are roughly independent) and the **signal variance** sf2 (the prior variance of f(x) at every x).

### Regression

Observations are noisy, yᵢ = f(xᵢ) + εᵢ with εᵢ ~ N(0, sn2) independent. Write X for the n training inputs, X* for m test inputs, and

```text
K   = k(X, X)     (n × n)       K* = k(X, X*)   (n × m)       K** = k(X*, X*)   (m × m)
```

Under the prior, y and f* = f(X*) are jointly Gaussian:

```text
[ y  ]        (     [ K + sn2·I    K*  ] )
[ f* ]  ~  N  ( 0,  [ K*ᵀ          K** ] )
```

The noise adds sn2 to the diagonal of the y block only: noise is independent of everything, so it does not change any covariance between distinct variables. The conditional of a Gaussian (3.6: μ_a|b = μ_a + Σ_ab Σ_bb⁻¹(x_b − μ_b), Σ_a|b = Σ_aa − Σ_ab Σ_bb⁻¹ Σ_ba) gives the posterior at once:

```text
f* | X, y, X*  ~  N( mean, cov )
mean = K*ᵀ (K + sn2·I)⁻¹ y
cov  = K** − K*ᵀ (K + sn2·I)⁻¹ K*
```

For a noisy *observation* y* at a test point add sn2 to the diagonal of cov. Three facts can be read off. The mean is linear in y. The covariance does not depend on y at all, only on where the inputs are. And the mean, written as k(x*)ᵀα with α = (K + sn2·I)⁻¹y, is exactly kernel ridge regression from [7.3](../03-kernels-and-rkhs/README.md) with λ = sn2: the GP mean is the KRR prediction, and the GP adds an error bar.

### The weight-space view

Take Bayesian linear regression f(x) = φ(x)ᵀw with features φ(x) ∈ ℝ^p and prior w ~ N(0, Σ_p). Then f(x) is a linear function of a Gaussian vector, so any finite set of values is jointly Gaussian with

```text
E[f(x)] = 0,      Cov[f(x), f(x')] = φ(x)ᵀ Σ_p φ(x')
```

That is a GP with kernel k(x, x') = φ(x)ᵀ Σ_p φ(x'). Its GP posterior equals the Bayesian linear regression posterior exactly ([Rasmussen and Williams 2006](#references), section 2.1). The function-space view needs an n × n solve, the weight-space view a p × p one. The SE kernel corresponds to infinitely many features (7.3, Step 2), where only the function-space view is computable.

### Computing it: Cholesky, never an inverse

Never form (K + sn2·I)⁻¹. Factor K + sn2·I = LLᵀ once ([3.6](../../03-probability-and-statistics/06-multivariate-gaussian/README.md)) and solve triangular systems (Rasmussen and Williams 2006, Algorithm 2.1):

```text
L     = cholesky(K + sn2·I)
alpha = Lᵀ \ (L \ y)           # (K + sn2·I)⁻¹ y
mean  = K*ᵀ alpha
v     = L \ K*
cov   = K** − vᵀ v
```

Here A \ b means "solve Ax = b". The factorization costs O(n³) and is done once; each test point then costs O(n) for the mean and O(n²) for the variance. This is why exact GPs are used up to a few thousand training points, and why sparse approximations with m ≪ n inducing points, costing O(nm²), exist ([Titsias 2009](#references)).

### Choosing hyperparameters: the marginal likelihood

The hyperparameters θ = (ell, sf2, sn2) change the fit completely. Cross-validation would work, but the GP offers something better. Integrating out f, the data alone are Gaussian, y | X, θ ~ N(0, K_y) with K_y = K + sn2·I, so

```text
log p(y | X, θ) = −½ yᵀ K_y⁻¹ y   −   ½ log det K_y   −   (n/2) log 2π
                    data fit           complexity penalty     constant
```

This is the **log marginal likelihood** (or evidence). It is not the likelihood of one fitted function; it averages over all functions the prior allows. The two terms pull in opposite directions. A very short length-scale lets the prior reach almost any data set, so the data-fit term is good, but the prior spreads its probability over so many possible data sets that log det K_y is large and the penalty is severe. A very long length-scale is cheap in complexity but cannot fit. Maximizing the sum is an automatic Occam's razor ([Rasmussen and Williams 2006](#references), section 5.4.1). With the Cholesky factor, log det K_y = 2 Σᵢ log Lᵢᵢ.

The gradient has a closed form. Using ∂(K⁻¹)/∂θ = −K⁻¹(∂K/∂θ)K⁻¹ and ∂ log det K/∂θ = tr(K⁻¹ ∂K/∂θ) (both from [2.12 Matrix calculus](../../02-math-foundations/12-matrix-calculus/README.md)):

```text
∂/∂θⱼ log p(y | X, θ) = ½ yᵀ K_y⁻¹ (∂K_y/∂θⱼ) K_y⁻¹ y − ½ tr( K_y⁻¹ ∂K_y/∂θⱼ )
                      = ½ tr( (α αᵀ − K_y⁻¹) ∂K_y/∂θⱼ ),        α = K_y⁻¹ y
```

We optimize log ell, log sf2 and log sn2, which keeps them positive. With the SE kernel, writing D² for the matrix of squared distances and K_f for the noise-free Gram matrix:

```text
∂K_y/∂ log ell = K_f ⊙ D² / ell²      ∂K_y/∂ log sf2 = K_f      ∂K_y/∂ log sn2 = sn2·I
```

where ⊙ is the elementwise product. The objective is not convex, so restart the optimizer from several points.

## Build it

The from-scratch code is in [`src/gp_regression.py`](src/gp_regression.py).

### Step 1: the prior is a Gaussian over function values

```python
import numpy as np
from gp_regression import se_kernel, sample_prior

X3 = np.array([[0.0], [0.5], [2.0]])
print("kernel matrix K:\n", np.round(se_kernel(X3, X3), 4))
F = sample_prior(X3, 20_000, np.random.default_rng(0))     # 20,000 functions, each seen at 3 inputs
print("empirical covariance of 20,000 prior draws:\n", np.round(np.cov(F.T), 3))
for ell in [0.3, 1.0, 3.0]:
    print(f"ell = {ell}: correlation of f(0) and f(1) = {np.exp(-0.5 / ell**2):.4f}")
```

Expected output:

```text
kernel matrix K:
 [[1.     0.8825 0.1353]
 [0.8825 1.     0.3247]
 [0.1353 0.3247 1.    ]]
empirical covariance of 20,000 prior draws:
 [[0.992 0.877 0.134]
 [0.877 1.    0.329]
 [0.134 0.329 1.003]]
ell = 0.3: correlation of f(0) and f(1) = 0.0039
ell = 1.0: correlation of f(0) and f(1) = 0.6065
ell = 3.0: correlation of f(0) and f(1) = 0.9460
```

`sample_prior` draws f = Lz with z standard normal, so Cov[f] = LLᵀ = K, and the sample covariance agrees to about 0.01, the Monte Carlo error with 20,000 draws. Inputs 0 and 0.5 are strongly coupled (0.88); 0 and 2 barely (0.14). The length-scale sets how fast correlation decays: with ell = 0.3, f(0) and f(1) are practically independent and the sampled functions wiggle; with ell = 3 they move together and the functions are nearly straight over that range. sample_prior adds a tiny "jitter" of 10⁻⁸ to the diagonal because SE Gram matrices on close inputs are numerically singular.

### Step 2: conditioning on three exact observations

With no noise (sn2 → 0) the posterior must pass through the data. We use sn2 = 10⁻¹⁰ to keep the Cholesky factor defined.

```python
from gp_regression import gp_posterior

X_obs = np.array([[-2.0], [0.0], [1.5]])
y_obs = np.array([-1.0, 0.5, 1.0])
X_query = np.array([[-2.0], [-1.0], [0.0], [1.5], [3.0], [6.0]])
mean, cov, _ = gp_posterior(X_obs, y_obs, X_query, ell=1.0, sf2=1.0, sn2=1e-10)
std = np.sqrt(np.clip(np.diag(cov), 0, None))       # clip round-off negatives like -1e-16
print("    x     mean      std")
for xq, m_, s_ in zip(X_query.ravel(), mean, std):
    print(f"{xq:5.1f} {m_:8.4f} {s_:8.4f}")
```

Expected output:

```text
    x     mean      std
 -2.0  -1.0000   0.0000
 -1.0  -0.3831   0.5769
  0.0   0.5000   0.0000
  1.5   1.0000   0.0000
  3.0   0.2920   0.9405
  6.0   0.0000   1.0000
```

At the three observed inputs the mean equals the data and the standard deviation is 0. Between them (x = −1) the mean is a smooth blend and the uncertainty is moderate. At x = 3, 1.5 length-scales from the nearest point, the mean has decayed most of the way back to the prior mean 0 and the standard deviation is almost the prior's 1. At x = 6 the data say nothing and the posterior *is* the prior.

### Step 3: noisy regression and calibrated error bars

Twenty-five noisy observations of f(x) = sin(2x) + 0.3x on [−3, 3], noise standard deviation 0.2, so sn2 = 0.04. We fix ell = 0.7 and sf2 = 1 for now.

```python
def f_true(x):
    return np.sin(2 * x) + 0.3 * x


rng = np.random.default_rng(1)
x_tr = np.sort(rng.uniform(-3, 3, 25))
y_tr = f_true(x_tr) + rng.normal(0, 0.2, x_tr.size)
X_tr = x_tr[:, None]
X_grid = np.linspace(-4, 4, 401)[:, None]

mean, cov, lml = gp_posterior(X_tr, y_tr, X_grid, ell=0.7, sf2=1.0, sn2=0.04)
std = np.sqrt(np.diag(cov))
xg, fg = X_grid.ravel(), f_true(X_grid.ravel())
inside = np.abs(fg - mean) <= 1.96 * std
data_range = (xg >= -3) & (xg <= 3)
print(f"RMSE of the mean on [-3, 3]: {np.sqrt(np.mean((mean - fg)[data_range] ** 2)):.3f}")
print(f"true f inside the 95% band on [-3, 3]: {inside[data_range].mean():.3f}")
print("    x   mean    std  true f")
for t in [-4.0, -3.0, 0.0, 3.0, 4.0]:
    i = np.argmin(np.abs(xg - t))
    print(f"{t:5.1f} {mean[i]:6.3f} {std[i]:6.3f} {fg[i]:6.3f}")
```

Expected output:

```text
RMSE of the mean on [-3, 3]: 0.166
true f inside the 95% band on [-3, 3]: 0.977
    x   mean    std  true f
 -4.0 -0.371  0.950 -2.189
 -3.0 -0.758  0.268 -0.621
  0.0 -0.104  0.101  0.000
  3.0  0.540  0.227  0.621
  4.0  0.521  0.931  2.189
```

Inside the data range the band covers the true function at 97.7% of grid points, close to the nominal 95%. Outside, the mean drifts back to 0 and the band widens to about ±1.9, so the model "knows it does not know": at x = 4 the true value 2.19 is 1.8 standard deviations away, inside the band. Note what the SE kernel does *not* do: it does not continue the upward trend 0.3x. A zero-mean GP with a stationary kernel forgets everything a few length-scales from the data. If you need extrapolation, put the trend into the mean function or add a linear kernel.

### Step 4: Bayesian linear regression is a GP

Features φ(x) = (1, x, x²) and prior w ~ N(0, diag(1, 0.5, 0.25)). Compute the predictive distribution in weight space (a 3 × 3 problem) and in function space with the kernel φ(x)ᵀΣ_pφ(x') (a 25 × 25 problem).

```python
from gp_regression import bayes_linreg_predict, gp_predict


def phi(x):
    return np.column_stack([np.ones_like(x), x, x**2])


Sigma_p = np.diag([1.0, 0.5, 0.25])
P_tr, P_grid = phi(x_tr), phi(xg)
m_w, C_w = bayes_linreg_predict(P_tr, y_tr, P_grid, Sigma_p, sn2=0.04)
m_f, C_f, _ = gp_predict(P_tr @ Sigma_p @ P_tr.T, P_tr @ Sigma_p @ P_grid.T,
                         P_grid @ Sigma_p @ P_grid.T, y_tr, sn2=0.04)
print("means agree:", np.allclose(m_w, m_f), "| covariances agree:", np.allclose(C_w, C_f))
print("rank of the 25 x 25 kernel matrix:", np.linalg.matrix_rank(P_tr @ Sigma_p @ P_tr.T))
```

Expected output:

```text
means agree: True | covariances agree: True
rank of the 25 x 25 kernel matrix: 3
```

Identical to round-off. The kernel matrix of a p-feature model has rank at most p, which is why the noise term sn2·I is needed to make K + sn2·I invertible. The SE kernel's Gram matrix, in contrast, has full rank for distinct inputs (in exact arithmetic), a sign of its infinitely many features.

### Step 5: the marginal likelihood picks the length-scale

The marginal likelihood splits into the data-fit and complexity terms. Watch them trade off as ell changes, with sf2 = 1 and sn2 = 0.04 fixed.

```python
from gp_regression import lml_terms

print("  ell   data fit  complexity     total")
for ell in [0.05, 0.2, 0.7, 2.0, 5.0]:
    fit, comp, const = lml_terms(np.log([ell, 1.0, 0.04]), X_tr, y_tr)
    print(f"{ell:5.2f} {fit:10.2f} {comp:11.2f} {fit + comp + const:9.2f}")
```

Expected output:

```text
  ell   data fit  complexity     total
 0.05      -3.69        2.33    -24.33
 0.20      -4.57       12.42    -15.13
 0.70     -10.07       24.25     -8.80
 2.00     -50.35       31.20    -42.13
 5.00     -72.93       34.32    -61.59
```

The complexity column is −½ log det K_y, so larger means simpler; the constant −(25/2) log 2π = −22.97 is the same in every row. At ell = 0.05 the prior functions are so rough that most pairs of training points are nearly uncorrelated, and the data-fit term is the best in the table (−3.69). But such a prior could have produced almost any data set, and the complexity term (2.33) charges for that. At ell = 5 the prior allows only gently curving functions: cheap in complexity (34.32), terrible in fit (−72.93). The sum peaks in between; among these values ell = 0.7 is best.

Now optimize all three hyperparameters with L-BFGS-B and the analytic gradient. First check the gradient against central finite differences.

```python
from gp_regression import fit_hyperparameters, log_marginal_likelihood

theta = np.log([0.7, 1.0, 0.04])
_, grad = log_marginal_likelihood(theta, X_tr, y_tr, return_grad=True)
h = 1e-5
fd = np.array([(log_marginal_likelihood(theta + h * e, X_tr, y_tr)
                - log_marginal_likelihood(theta - h * e, X_tr, y_tr)) / (2 * h) for e in np.eye(3)])
print("analytic gradient:", np.round(grad, 6))
print("finite difference:", np.round(fd, 6))

theta_hat, best_lml = fit_hyperparameters(X_tr, y_tr, np.log([1.0, 1.0, 0.1]), n_restarts=5)
ell_hat, sf2_hat, sn2_hat = np.exp(theta_hat)
print(f"fitted ell = {ell_hat:.3f}, sf2 = {sf2_hat:.3f}, sn2 = {sn2_hat:.4f} "
      f"(noise std {np.sqrt(sn2_hat):.3f}), log marginal likelihood = {best_lml:.4f}")
```

Expected output:

```text
analytic gradient: [ 3.225243 -1.760883 -0.666194]
finite difference: [ 3.225243 -1.760883 -0.666194]
fitted ell = 0.681, sf2 = 0.510, sn2 = 0.0382 (noise std 0.196), log marginal likelihood = -8.1939
```

The analytic and numerical gradients agree to all printed digits. The fitted noise standard deviation, 0.196, recovers the true 0.2 from 25 points without any held-out data, and the fitted length-scale, 0.68, is close to the 0.7 we guessed. The signal variance moved most, from 1 to 0.51, because the three hyperparameters are fitted jointly.

## Use it

scikit-learn's `GaussianProcessRegressor` implements Algorithm 2.1. Build the same model as a kernel expression: `ConstantKernel` is sf2, `RBF` has the length-scale, and `WhiteKernel` adds sn2 on the diagonal. Set `alpha=0` because the noise is already in the kernel (the default `alpha=1e-10` is jitter), and `optimizer=None` to keep the hyperparameters fixed.

```python
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.kernel_ridge import KernelRidge

kernel = ConstantKernel(1.0, "fixed") * RBF(0.7, "fixed") + WhiteKernel(0.04, "fixed")
sk = GaussianProcessRegressor(kernel, alpha=0.0, optimizer=None).fit(X_tr, y_tr)
sk_mean, sk_std = sk.predict(X_grid, return_std=True)
print("max |mean difference|:", f"{np.abs(sk_mean - mean).max():.1e}")
print("max |std difference| (sklearn's std includes the noise):",
      f"{np.abs(sk_std - np.sqrt(std**2 + 0.04)).max():.1e}")
print(f"log marginal likelihood: ours {lml:.6f}, sklearn {sk.log_marginal_likelihood_value_:.6f}")

krr = KernelRidge(alpha=0.04 / 1.0, kernel="rbf", gamma=1 / (2 * 0.7**2)).fit(X_tr, y_tr)
print("kernel ridge with lambda = sn2/sf2 equals the GP mean:", np.allclose(krr.predict(X_grid), mean))

sk_fit = GaussianProcessRegressor(ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.1), alpha=0.0,
                                  n_restarts_optimizer=5, random_state=0).fit(X_tr, y_tr)
print("sklearn fitted kernel:", sk_fit.kernel_)
print(f"sklearn log marginal likelihood: {sk_fit.log_marginal_likelihood_value_:.4f}")
```

Expected output:

```text
max |mean difference|: 1.9e-14
max |std difference| (sklearn's std includes the noise): 1.0e-14
log marginal likelihood: ours -8.798249, sklearn -8.798249
kernel ridge with lambda = sn2/sf2 equals the GP mean: True
sklearn fitted kernel: 0.714**2 * RBF(length_scale=0.681) + WhiteKernel(noise_level=0.0382)
sklearn log marginal likelihood: -8.1939
```

Agreement to round-off, and the same optimum (sklearn prints sf2 as 0.714² = 0.510). Two details trip people up. When the kernel contains a `WhiteKernel`, `predict(return_std=True)` returns the standard deviation of a noisy observation y*, not of f*. And `KernelRidge(kernel="rbf")` has no amplitude, so its λ is sn2/sf2, not sn2.

For more than a few thousand points use a sparse or structured method: GPyTorch and GPflow implement inducing-point and variational GPs (not installed here). For classification (`GaussianProcessClassifier`), the Bernoulli likelihood breaks conjugacy and the posterior must be approximated: scikit-learn's `GaussianProcessClassifier` uses Laplace's method, and expectation propagation and variational inference ([7.9](../09-variational-inference/README.md)) are the other standard choices; see Rasmussen and Williams (2006), chapter 3.

## Common mistakes

- **Inverting K.** `np.linalg.inv(K) @ y` loses digits when K is ill-conditioned (any SE kernel on close inputs) and can give negative variances. Use a Cholesky factor and triangular solves, add jitter if needed.
- **Confusing f* and y* uncertainty.** The band for the latent function excludes noise; the band for new observations adds sn2. Check which one your library returns.
- **Expecting extrapolation.** A zero-mean stationary GP reverts to the prior mean a few length-scales from the data (Step 3). Model trends in the mean or with a linear or periodic kernel.
- **Trusting one optimizer run.** The marginal likelihood can have several local maxima, for example "short length-scale, little noise" versus "long length-scale, lots of noise". Restart, and read the fitted noise level as a sanity check.
- **Unscaled inputs and outputs.** One length-scale for features of very different units fails; standardize inputs or use one length-scale per feature (automatic relevance determination). Centre y, or set `normalize_y=True`, because the prior mean is 0.

## Summary

- f ~ GP(m, k): every finite set of function values is jointly Gaussian with covariance k(xᵢ, xⱼ). The kernel encodes smoothness and scale.
- Posterior: mean = K*ᵀ(K + sn2·I)⁻¹y, cov = K** − K*ᵀ(K + sn2·I)⁻¹K*, straight from Gaussian conditioning. The mean equals kernel ridge regression with λ = sn2.
- Bayesian linear regression with prior N(0, Σ_p) is a GP with kernel φ(x)ᵀΣ_pφ(x').
- log p(y | X, θ) = −½yᵀK_y⁻¹y − ½ log det K_y − (n/2) log 2π trades fit against complexity; maximize it with the gradient ½ tr((ααᵀ − K_y⁻¹) ∂K_y/∂θ).
- Compute with a Cholesky factor: O(n³) once, then O(n) per mean and O(n²) per variance. Beyond a few thousand points, use sparse approximations.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Krige, D. G. (1951). A statistical approach to some basic mine valuation problems on the Witwatersrand. *Journal of the Chemical, Metallurgical and Mining Society of South Africa*, 52(6), 119–139.
- Matheron, G. (1963). Principles of geostatistics. *Economic Geology*, 58(8), 1246–1266. https://doi.org/10.2113/gsecongeo.58.8.1246
- O'Hagan, A. (1978). Curve fitting and optimal design for prediction. *Journal of the Royal Statistical Society, Series B*, 40(1), 1–42.
- Neal, R. M. (1996). *Bayesian Learning for Neural Networks*. Lecture Notes in Statistics 118, Springer. https://doi.org/10.1007/978-1-4612-0745-0
- Williams, C. K. I., Rasmussen, C. E. (1996). Gaussian processes for regression. *Advances in Neural Information Processing Systems 8*, 514–520.
- Rasmussen, C. E., Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. Chapters 2 (regression, Algorithm 2.1), 4 (kernels) and 5 (marginal likelihood). http://gaussianprocess.org/gpml/
- Titsias, M. (2009). Variational learning of inducing variables in sparse Gaussian processes. *Proceedings of AISTATS 2009*, PMLR 5, 567–574. https://proceedings.mlr.press/v5/titsias09a.html
- Snoek, J., Larochelle, H., Adams, R. P. (2012). Practical Bayesian optimization of machine learning algorithms. *Advances in Neural Information Processing Systems 25*. https://arxiv.org/abs/1206.2944
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Section 6.4.
- scikit-learn developers. Gaussian processes. https://scikit-learn.org/stable/modules/gaussian_process.html
