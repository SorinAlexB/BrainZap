# 7.10 Bayesian linear regression

> Track: **Deep** · Time: ~80 min · Prerequisites: [3.6 The multivariate Gaussian](../../03-probability-and-statistics/06-multivariate-gaussian/README.md), [3.13 Bayesian inference](../../03-probability-and-statistics/13-bayesian-inference/README.md), [6.2 Linear regression](../../06-classical-ml/02-linear-regression/README.md)
>
> You will be able to: derive the Gaussian posterior over the weights of a linear model by completing the square, predict with error bars that separate parameter uncertainty from noise, compute and use the marginal likelihood to choose the model complexity and the prior strength, and show that the result is a Gaussian process with kernel φ(x)ᵀS₀φ(x′).

**Origin.** Dennis Lindley and Adrian Smith worked out the Bayesian treatment of the linear model in 1972 ([Lindley and Smith 1972](#references)). David MacKay's evidence framework ([MacKay 1992](#references)) added the idea of setting the prior strength and the noise level by maximizing the marginal likelihood. This chapter follows [Deisenroth, Faisal and Ong (2020), Section 9.3](#references).

## Why this matters

Ridge regression ([6.4](../../06-classical-ml/04-regularization/README.md)) returns one weight vector. Bayesian linear regression returns a whole distribution over weight vectors, and so a prediction with an honest error bar: wide where the data are sparse, narrow where they are dense. The same machinery answers a question that cross-validation answers clumsily, how complex the model should be and how strongly to regularize, using only the training data, through the marginal likelihood of [3.13](../../03-probability-and-statistics/13-bayesian-inference/README.md). And it is the cleanest case of a pattern used in Gaussian processes ([7.7](../07-gaussian-processes/README.md)), Kalman filters and Bayesian neural-network approximations: everything stays Gaussian, so the answers are linear algebra.

## Intuition

Fit a line to three points and you can draw many lines that nearly fit. A single fitted line hides that. Bayesian regression keeps all of them, weighted by how plausible each is: the prior says which weights were plausible before the data; the likelihood says how well each weight vector explains the data; the posterior is their product, renormalized. With Gaussian prior and Gaussian noise, the posterior is again a Gaussian over the weights: a mean (the best single guess) and a covariance (which directions in weight space the data pinned down and which they left open).

Predictions inherit this. The predicted value at a new input is the average over all plausible weight vectors, and its spread has two parts: the leftover uncertainty about the weights, which grows away from the data, and the noise in the measurements, which does not.

## The idea, precisely

### Model, prior, likelihood

For inputs xₙ with feature vectors φ(xₙ) ∈ ℝᵖ stacked into an N × p matrix Φ, assume

```text
y = Φw + ε,      ε ~ N(0, σ²I),      w ~ N(m₀, S₀).
```

The likelihood is p(y | w) = N(y | Φw, σ²I) and the prior is p(w) = N(w | m₀, S₀). The features can be anything fixed in advance (polynomials, Fourier terms, radial basis functions); the model is linear in w, not in x.

### The posterior, by completing the square

Up to terms that do not involve w,

```text
−2 log p(w | y) = σ⁻² ‖y − Φw‖² + (w − m₀)ᵀ S₀⁻¹ (w − m₀) + const
                = wᵀ (S₀⁻¹ + σ⁻² ΦᵀΦ) w − 2 wᵀ (S₀⁻¹ m₀ + σ⁻² Φᵀy) + const.
```

This is a quadratic in w, so the posterior is Gaussian. Matching it to −2 log N(w | m_N, S_N) = wᵀS_N⁻¹w − 2wᵀS_N⁻¹m_N + const gives

```text
S_N = (S₀⁻¹ + σ⁻² ΦᵀΦ)⁻¹,        m_N = S_N (S₀⁻¹ m₀ + σ⁻² Φᵀy).
```

The posterior **precision** is the prior precision plus σ⁻²ΦᵀΦ: information adds, and each observation adds σ⁻²φφᵀ. The same result follows from the Gaussian conditioning rules of [3.6](../../03-probability-and-statistics/06-multivariate-gaussian/README.md) applied to the joint Gaussian of (w, y).

**Connections.** With m₀ = 0 and S₀ = τ²I the posterior mean is

```text
m_N = (ΦᵀΦ + (σ²/τ²) I)⁻¹ Φᵀy,
```

which is ridge regression with penalty λ = σ²/τ²: **the MAP estimate is the ridge solution** (the Gaussian posterior's mode is its mean). As the prior widens, S₀ → ∞, the prior precision vanishes and m_N → (ΦᵀΦ)⁻¹Φᵀy, the maximum likelihood (ordinary least squares) estimate.

**Sequential updating.** Because the posterior is Gaussian with the same form as the prior, it can serve as the prior for the next observation. Updating one observation at a time ends in exactly the same (m_N, S_N) as the batch formula, since both only add σ⁻²φφᵀ to the precision and σ⁻²φy to the precision-weighted mean.

### The predictive distribution

For a new input with features φ*, the noise-free function value f* = φ*ᵀw is Gaussian, being linear in a Gaussian vector, and a noisy observation adds independent noise:

```text
p(f* | y)  = N( φ*ᵀ m_N,  φ*ᵀ S_N φ* ),
p(y* | y)  = N( φ*ᵀ m_N,  φ*ᵀ S_N φ* + σ² ).
```

The variance has two parts: **parameter uncertainty** φ*ᵀS_Nφ*, which depends on where φ* lies relative to the training data and grows away from them, and **noise** σ², which does not shrink however much data you collect. A plug-in prediction with the MAP weights alone, φ*ᵀm_N, has the same mean but no parameter uncertainty and so gives error bars that are too narrow wherever the weights are poorly determined.

### The marginal likelihood

Integrating the weights out gives the evidence of [3.13](../../03-probability-and-statistics/13-bayesian-inference/README.md) in closed form. Since y = Φw + ε is a linear function of the independent Gaussians w and ε,

```text
p(y | Φ) = N( y | Φ m₀,  Φ S₀ Φᵀ + σ² I ).
```

Evaluating its log directly needs an N × N Cholesky factorization (never an explicit inverse). The matrix inversion lemma and the determinant lemma give an equivalent form that needs only p × p matrices,

```text
log p(y) = −½ [ σ⁻²‖y − Φm_N‖² + (m_N − m₀)ᵀS₀⁻¹(m_N − m₀) + N log σ² + log |S₀| + log |S_N⁻¹| + N log 2π ],
```

which is cheaper when there are fewer features than data points. The first two terms are the data fit and the weight penalty at the posterior mean, the log-determinants are the Occam penalty: they punish a model whose prior allows many weight vectors the data do not support. Choosing the polynomial degree, or the prior precision λ = 1/τ² and noise level σ², by maximizing this quantity is the model-comparison idea of [3.13](../../03-probability-and-statistics/13-bayesian-inference/README.md) applied to regression.

### The Gaussian-process view

The function values f = Φw under the prior are jointly Gaussian with mean Φm₀ and covariance ΦS₀Φᵀ, so Bayesian linear regression is a Gaussian process with kernel k(x, x′) = φ(x)ᵀS₀φ(x′). Predicting through that kernel (an N × N solve) gives the same numbers as the weight-space formulas above (a p × p solve). [Chapter 7.7](../07-gaussian-processes/README.md) starts from the kernel side and works with kernels that correspond to infinitely many features.

## Build it

All code is in [`src/bayes_linreg.py`](src/bayes_linreg.py).

### Step 1: the posterior, and its two limits

Twelve noisy points from the quadratic f(x) = 0.5 − 1.5x + 2x².

```python
import numpy as np
from bayes_linreg import map_ridge, poly_features, posterior

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(-1, 1, 12))
y = 0.5 - 1.5 * x + 2 * x**2 + rng.normal(0, 0.2, 12)
Phi = poly_features(x, 2)
sigma2, tau2 = 0.04, 1.0

mN, SN = posterior(Phi, y, np.zeros(3), tau2 * np.eye(3), sigma2)
print("posterior mean:", np.round(mN, 3), " (true weights 0.5, -1.5, 2.0)")
print("posterior std :", np.round(np.sqrt(np.diag(SN)), 3))
print("ridge with lambda = sigma2 / tau2:", np.round(map_ridge(Phi, y, sigma2 / tau2), 3))
wide = posterior(Phi, y, np.zeros(3), 1e8 * np.eye(3), sigma2)[0]
print("very wide prior vs least squares:", np.round(wide, 3), np.round(np.linalg.lstsq(Phi, y, rcond=None)[0], 3))
```

Expected output:

```text
posterior mean: [ 0.51  -1.336  1.847]  (true weights 0.5, -1.5, 2.0)
posterior std : [0.103 0.094 0.18 ]
ridge with lambda = sigma2 / tau2: [ 0.51  -1.336  1.847]
very wide prior vs least squares: [ 0.491 -1.336  1.891] [ 0.491 -1.336  1.891]
```

### Step 2: one observation at a time gives the same answer

```python
from bayes_linreg import sequential_posterior

m_seq, S_seq = sequential_posterior(Phi, y, np.zeros(3), tau2 * np.eye(3), sigma2)
print("sequential = batch (mean, covariance):", np.allclose(m_seq, mN), np.allclose(S_seq, SN))

for n in [1, 2, 4, 8, 12]:
    m, S = sequential_posterior(Phi[:n], y[:n], np.zeros(3), tau2 * np.eye(3), sigma2)
    print(f"after {n:2d} points: posterior std of the weights = {np.round(np.sqrt(np.diag(S)), 3)}")
```

Expected output:

```text
sequential = batch (mean, covariance): True True
after  1 points: posterior std of the weights = [0.817 0.819 0.821]
after  2 points: posterior std of the weights = [0.804 0.818 0.82 ]
after  4 points: posterior std of the weights = [0.364 0.797 0.602]
after  8 points: posterior std of the weights = [0.118 0.264 0.375]
after 12 points: posterior std of the weights = [0.103 0.094 0.18 ]
```

The uncertainty about every weight shrinks as data arrive, and the largest remaining uncertainty is in the directions the inputs have explored least.

### Step 3: predictive error bars, near and far from the data

```python
from bayes_linreg import predictive

xs = np.array([0.0, 0.9, 2.0, 4.0])
Ps = poly_features(xs, 2)
mean, var = predictive(Ps, mN, SN, sigma2, noisy=False)
_, var_noisy = predictive(Ps, mN, SN, sigma2, noisy=True)
truth = 0.5 - 1.5 * xs + 2 * xs**2
print("x            :", xs)
print("predictive m :", np.round(mean, 2), " truth:", np.round(truth, 2))
print("param std    :", np.round(np.sqrt(var), 3))
print("with noise   :", np.round(np.sqrt(var_noisy), 3), " (never below sigma =", np.sqrt(sigma2), ")")
```

Expected output:

```text
x            : [0.  0.9 2.  4. ]
predictive m : [ 0.51  0.8   5.23 24.71]  truth: [ 0.5   0.77  5.5  26.5 ]
param std    : [0.103 0.133 0.736 2.976]
with noise   : [0.225 0.24  0.762 2.983]  (never below sigma = 0.2 )
```

Inside the training range [−1, 1] the parameter uncertainty is far smaller than the noise. At x = 4, well outside, it dominates and the error bar is many times wider; a MAP plug-in prediction would have reported only the noise level there, and a model that believes it is certain about an extrapolation is a model to distrust.

### Step 4: the evidence picks the polynomial degree

```python
from scipy.stats import multivariate_normal
from bayes_linreg import log_evidence, log_evidence_weight_space

P2 = poly_features(x, 2)
ref = multivariate_normal(P2 @ np.zeros(3), P2 @ (tau2 * np.eye(3)) @ P2.T + sigma2 * np.eye(12)).logpdf(y)
print("log-evidence: Cholesky", round(log_evidence(P2, y, np.zeros(3), tau2 * np.eye(3), sigma2), 4),
      "| weight-space", round(log_evidence_weight_space(P2, y, np.zeros(3), tau2 * np.eye(3), sigma2), 4),
      "| scipy", round(float(ref), 4))
for d in range(0, 8):
    Pd = poly_features(x, d)
    le = log_evidence(Pd, y, np.zeros(d + 1), tau2 * np.eye(d + 1), sigma2)
    fit = float(-0.5 * np.sum((y - Pd @ np.linalg.lstsq(Pd, y, rcond=None)[0]) ** 2) / sigma2)
    print(f"degree {d}: log-evidence {le:9.2f}   best-fit log-likelihood term {fit:8.2f}")
```

Expected output:

```text
log-evidence: Cholesky -4.3466 | weight-space -4.3466 | scipy -4.3466
degree 0: log-evidence   -262.37   best-fit log-likelihood term  -266.97
degree 1: log-evidence    -55.09   best-fit log-likelihood term   -55.58
degree 2: log-evidence     -4.35   best-fit log-likelihood term    -2.84
degree 3: log-evidence     -4.83   best-fit log-likelihood term    -2.64
degree 4: log-evidence     -5.26   best-fit log-likelihood term    -2.19
degree 5: log-evidence     -5.65   best-fit log-likelihood term    -1.97
degree 6: log-evidence     -5.95   best-fit log-likelihood term    -1.79
degree 7: log-evidence     -6.19   best-fit log-likelihood term    -1.35
```

The fit term keeps improving with degree (higher degrees can only fit better), but the evidence peaks at the true degree 2 and falls afterwards: the extra flexibility spreads the prior over functions the data do not need. Degrees 0 and 1 are punished the other way, for fitting badly.

### Step 5: learning the prior strength and the noise from the data

Set S₀ = I/λ and the noise precision α = 1/σ², and maximize the evidence over (α, λ) with the fixed-point updates (the "evidence framework" of [MacKay 1992](#references)). Compare with scikit-learn's `BayesianRidge`, which uses the same updates.

```python
from sklearn.linear_model import BayesianRidge
from bayes_linreg import evidence_maximization

P5 = poly_features(x, 5)
alpha, lam = evidence_maximization(P5, y)
br = BayesianRidge(fit_intercept=False, alpha_1=0, alpha_2=0, lambda_1=0, lambda_2=0, tol=1e-12, max_iter=5000).fit(P5, y)
print(f"ours   : noise precision {alpha:.3f} (sigma = {alpha**-0.5:.3f}), weight precision {lam:.3f}")
print(f"sklearn: noise precision {br.alpha_:.3f} (sigma = {br.alpha_**-0.5:.3f}), weight precision {br.lambda_:.3f}")
m5, S5 = posterior(P5, y, np.zeros(6), np.eye(6) / lam, 1 / alpha)
print("posterior means agree:", np.allclose(m5, br.coef_, atol=1e-6), "| covariances agree:", np.allclose(S5, br.sigma_, atol=1e-6))
print("the learned noise level is close to the true 0.2:", abs(alpha**-0.5 - 0.2) < 0.06)
```

Expected output:

```text
ours   : noise precision 34.490 (sigma = 0.170), weight precision 0.949
sklearn: noise precision 34.490 (sigma = 0.170), weight precision 0.949
posterior means agree: True | covariances agree: True
the learned noise level is close to the true 0.2: True
```

The data alone set both the noise level (0.17, near the true 0.2) and the regularization strength, with no validation set. The posterior means and covariances agree with scikit-learn's to six decimals.

### Step 6: the same predictions as a Gaussian process

```python
from bayes_linreg import kernel_predict

Pg = poly_features(np.linspace(-1.5, 1.5, 30), 2)
m_w, v_w = predictive(Pg, mN, SN, sigma2, noisy=False)
m_k, C_k = kernel_predict(Phi, y, Pg, tau2 * np.eye(3), sigma2)
print("means agree:", np.allclose(m_w, m_k), "| variances agree:", np.allclose(v_w, np.diag(C_k)))
print("kernel matrix is", Phi.shape[0], "x", Phi.shape[0], "but has rank", np.linalg.matrix_rank(Phi @ (tau2 * np.eye(3)) @ Phi.T), "(the number of features)")
```

Expected output:

```text
means agree: True | variances agree: True
kernel matrix is 12 x 12 but has rank 3 (the number of features)
```

## Use it

`BayesianRidge` is the library version. With its learned precisions it returns the predictive mean and standard deviation directly. Here is the degree-5 model of Step 5 at the same four inputs.

```python
mean_sk, std_sk = br.predict(poly_features(np.array([0.0, 0.9, 2.0, 4.0]), 5), return_std=True)
mean_us, var_us = predictive(poly_features(np.array([0.0, 0.9, 2.0, 4.0]), 5), m5, S5, 1 / alpha, noisy=True)
print("sklearn  mean:", np.round(mean_sk, 3), " std:", [round(float(v), 1) for v in std_sk])
print("ours     mean:", np.round(mean_us, 3), " std:", [round(float(v), 1) for v in np.sqrt(var_us)])
```

Expected output:

```text
sklearn  mean: [ 0.482  0.745  4.702 50.719]  std: [0.2, 0.2, 19.0, 670.8]
ours     mean: [ 0.482  0.745  4.702 50.719]  std: [0.2, 0.2, 19.0, 670.8]
```

A degree-5 polynomial extrapolated to x = 4 predicts 50.7 where the truth is 26.5, but the error bar (670) says not to believe it. The two outputs agree to the printed digits.

## Common mistakes

- **Forgetting the noise term.** φ*ᵀS_Nφ* is the uncertainty about the function; predicting a new noisy measurement adds σ².
- **Inverting matrices.** Use Cholesky or a linear solve for S_N and for the N × N evidence; the explicit inverse is worse numerically and slower.
- **Treating the evidence as comparable across different datasets.** It is the probability of *this* y given the model; compare models on the same data.
- **Over-trusting the evidence.** It is only as good as the prior family. A degree selected by evidence is the best among the polynomials you offered, not the truth.
- **Believing the error bar far from the data.** The bar is correct only if the model class is: a Gaussian posterior over polynomial weights says nothing about whether the true function stays polynomial.

## Summary

- With prior w ~ N(m₀, S₀) and noise σ², the posterior is N(m_N, S_N) with S_N⁻¹ = S₀⁻¹ + σ⁻²ΦᵀΦ and m_N = S_N(S₀⁻¹m₀ + σ⁻²Φᵀy), by completing the square.
- The MAP estimate is ridge regression with λ = σ²/τ²; a very wide prior gives least squares; sequential and batch updates agree.
- Predictions are N(φ*ᵀm_N, φ*ᵀS_Nφ* + σ²): parameter uncertainty that grows away from the data, plus fixed noise.
- The marginal likelihood N(y | Φm₀, ΦS₀Φᵀ + σ²I) has a closed form, selects model complexity, and its maximization over the prior and noise precision is the evidence framework used by `BayesianRidge`.
- It is a Gaussian process with kernel φ(x)ᵀS₀φ(x′), the bridge to [7.7](../07-gaussian-processes/README.md).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Lindley, D. V., Smith, A. F. M. (1972). Bayes estimates for the linear model. *Journal of the Royal Statistical Society B*, 34(1), 1–41. https://doi.org/10.1111/j.2517-6161.1972.tb00885.x
- MacKay, D. J. C. (1992). Bayesian interpolation. *Neural Computation*, 4(3), 415–447. https://doi.org/10.1162/neco.1992.4.3.415
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Sections 9.3.1 to 9.3.5 (Bayesian linear regression, predictive distribution, marginal likelihood).
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Sections 3.3 (Bayesian linear regression) and 3.5 (the evidence approximation).
- Rasmussen, C. E., Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. Section 2.1 (the weight-space view). https://gaussianprocess.org/gpml/
