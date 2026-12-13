# 3.9 Estimation: MLE and MAP

> Track: **Core** · Time: ~75 min · Prerequisites: [3.2 Conditional probability and Bayes' rule](../02-conditional-probability-and-bayes/README.md), [3.5 Common distributions](../05-common-distributions/README.md), [2.9 Derivatives](../../02-math-foundations/09-derivatives/README.md)
>
> You will be able to: write down a likelihood, derive maximum likelihood and MAP estimates by hand for Bernoulli and Gaussian data, and show that ridge regression is MAP estimation with a Gaussian prior.

**Origin.** R. A. Fisher named and developed the method of maximum likelihood, after a first version in 1912, in his 1922 paper on the foundations of theoretical statistics ([Fisher 1922](#references)). Adding a prior and taking the most probable parameter goes back to Bayes and Laplace in the 18th century; the name "maximum a posteriori" is modern.

## Why this matters

Almost every loss function you will meet is a negative log-likelihood in disguise. Mean squared error is the Gaussian one, binary cross-entropy (log loss) is the Bernoulli one, and the softmax cross-entropy that trains language models is the categorical one. An L2 penalty on the weights (weight decay, in plain gradient descent) is a Gaussian prior. If you know where a loss comes from, you know what it assumes about the data, when it will break (outliers, tiny samples), and how to design a new one.

## Intuition

You flip a coin 10 times and see 7 heads. What is the coin's probability of heads, p?

For any candidate p, ask: *if the coin really had this p, how probable is what I saw?* That number, viewed as a function of p, is the **likelihood**. For one particular sequence with 7 heads and 3 tails it is p⁷(1 − p)³.

| candidate p | p⁷(1 − p)³ |
| --- | --- |
| 0.3 | 0.0000750 |
| 0.5 | 0.0009766 |
| 0.7 | 0.0022236 |
| 0.9 | 0.0004783 |

The likelihood is highest near 0.7. The **maximum likelihood estimate (MLE)** is the p that makes the data most probable, and here it is exactly 7/10.

Now suppose you saw 3 heads in 3 flips. The MLE says p = 1: the coin can never land tails. That is a silly conclusion from three flips, because you know coins are usually close to fair. **Maximum a posteriori (MAP)** estimation encodes that knowledge as a prior distribution over p and picks the p that is most probable *after* seeing the data. With a mild prior centred on 0.5, the answer for 3 heads in 3 flips becomes something like 0.8, not 1.

## The idea, precisely

**Likelihood.** Let x₁, …, xₙ be observations assumed independent and identically distributed (i.i.d.) with density or mass function p(x | θ), where θ is the unknown parameter. The likelihood is

```text
L(θ) = p(x₁ | θ) · p(x₂ | θ) · ... · p(xₙ | θ) = Π p(xᵢ | θ)
```

It is a function of θ with the data held fixed. It is *not* a probability distribution over θ: it need not integrate to 1.

**Log-likelihood.** Because log is increasing, maximizing L and maximizing ℓ(θ) = log L(θ) = Σ log p(xᵢ | θ) give the same θ. Sums are easier to differentiate than products, and they do not underflow on a computer (a product of 1,000 probabilities near 0.1 is 10⁻¹⁰⁰⁰, which is 0 in floating point).

**MLE.** θ̂_MLE = argmax_θ ℓ(θ). For smooth ℓ, set the derivative to zero and check it is a maximum.

**MAP.** Treat θ as random with a prior p(θ). Bayes' rule gives the posterior p(θ | x) = p(x | θ) p(θ) / p(x). The denominator p(x) does not depend on θ, so

```text
θ̂_MAP = argmax_θ [ ℓ(θ) + log p(θ) ]
```

MAP is MLE plus a term that pulls θ toward values the prior favours. In loss-function language: minimize (negative log-likelihood) + (negative log-prior), and the second term is a **regularizer**.

### Derivation 1: Bernoulli MLE

Each xᵢ is 0 or 1 with p(xᵢ | p) = pˣⁱ(1 − p)¹⁻ˣⁱ. With k = Σ xᵢ ones among n observations:

```text
ℓ(p)   = k log p + (n − k) log(1 − p)
ℓ'(p)  = k/p − (n − k)/(1 − p)
ℓ'(p) = 0   ⇒   k(1 − p) = (n − k)p   ⇒   p̂ = k/n
ℓ''(p) = −k/p² − (n − k)/(1 − p)² < 0      (a maximum)
```

The MLE is the fraction of ones. For 7 heads in 10, p̂ = 0.7.

### Derivation 2: Gaussian MLE

For xᵢ ~ N(μ, σ²), log p(xᵢ) = −½ log(2πσ²) − (xᵢ − μ)²/(2σ²). Summing,

```text
ℓ(μ, σ²) = −(n/2) log(2πσ²) − Σ (xᵢ − μ)² / (2σ²)

∂ℓ/∂μ  = Σ (xᵢ − μ) / σ² = 0             ⇒   μ̂  = (1/n) Σ xᵢ = x̄
∂ℓ/∂σ² = −n/(2σ²) + Σ (xᵢ − μ)² / (2σ⁴) = 0   ⇒   σ̂² = (1/n) Σ (xᵢ − x̄)²
```

Two lessons hide here. First, maximizing the Gaussian likelihood in μ is the same as minimizing Σ(xᵢ − μ)²: **least squares is Gaussian maximum likelihood**. Second, σ̂² divides by n, not n − 1. It is biased: its expected value is (n − 1)σ²/n. The MLE is not guaranteed to be unbiased; the familiar n − 1 version (from [3.4](../04-expectation-variance-covariance/README.md)) is a correction.

### Derivation 3: Bernoulli MAP with a Beta prior

The Beta(a, b) distribution on [0, 1] has density proportional to pᵃ⁻¹(1 − p)ᵇ⁻¹. Its mean is a/(a + b); a = b means "centred on 0.5", and larger a + b means "more confident". Adding the log-prior to the log-likelihood:

```text
ℓ(p) + log prior = (k + a − 1) log p + (n − k + b − 1) log(1 − p) + const
```

This has exactly the Bernoulli shape with k replaced by k + a − 1 and n by n + a + b − 2, so the same algebra gives

```text
p̂_MAP = (k + a − 1) / (n + a + b − 2)        (needs a, b > 1 for an interior maximum)
```

The prior acts like **pseudo-counts**: a − 1 imaginary heads and b − 1 imaginary tails added to the data. With a = b = 2 you get (k + 1)/(n + 2), which is **Laplace smoothing**, used for example in naive Bayes text classifiers. For 3 heads in 3 flips: (3 + 1)/(3 + 2) = 0.8. As n grows, the pseudo-counts are swamped and MAP approaches the MLE.

### Derivation 4: Gaussian mean with a Gaussian prior

Let σ² be known and put the prior μ ~ N(μ₀, τ²). Then

```text
ℓ(μ) + log prior = −Σ (xᵢ − μ)² / (2σ²) − (μ − μ₀)² / (2τ²) + const
derivative = 0   ⇒   μ̂_MAP = ( (n/σ²) x̄ + (1/τ²) μ₀ ) / ( n/σ² + 1/τ² )
```

The MAP is a weighted average of the sample mean x̄ and the prior mean μ₀. Each weight is a **precision** (one over a variance): n/σ² for the data, 1/τ² for the prior. More data or a vaguer prior (large τ²) moves the answer toward x̄. This pulling toward the prior is called **shrinkage**.

### Derivation 5: MAP with a Gaussian prior is L2 regularization

Linear regression with Gaussian noise: yᵢ = wᵀxᵢ + εᵢ with εᵢ ~ N(0, σ²). Stack the inputs as rows of a matrix X. The log-likelihood is

```text
ℓ(w) = −(1/(2σ²)) ‖y − Xw‖² + const
```

so the MLE minimizes ‖y − Xw‖²: ordinary least squares, solved by w = (XᵀX)⁻¹Xᵀy. Now add the prior w ~ N(0, τ²I), whose log-density is −‖w‖²/(2τ²) + const. The MAP minimizes

```text
(1/(2σ²)) ‖y − Xw‖² + (1/(2τ²)) ‖w‖²
```

Multiply by 2σ² (which does not move the minimum):

```text
‖y − Xw‖² + λ ‖w‖²       with   λ = σ² / τ²
```

That is **ridge regression** ([6.4](../../06-classical-ml/04-regularization/README.md)); scikit-learn's `Ridge` and chapter 6.4 call the penalty α instead of λ, with the same objective ‖y − Xw‖² + α‖w‖². (`Lasso` and `ElasticNet` divide the squared error by 2n, so their α is on a different scale.) Setting the gradient to zero gives w = (XᵀX + λI)⁻¹Xᵀy. A tight prior (small τ²) means a large penalty λ; a flat prior (τ² → ∞) means λ → 0 and back to least squares. These formulas have no intercept. With an intercept, give it a flat prior (do not penalise it), which is what `Ridge(fit_intercept=True)` does by centring X and y. The same argument with a Laplace prior, density ∝ exp(−|w|/s), gives an L1 penalty: the lasso.

## Build it

The functions live in [`src/mle_map.py`](src/mle_map.py). We import them, check each closed form against a brute-force numerical maximum, and watch MAP turn into MLE as data accumulates.

### Step 1: the coin likelihood, numerically

```python
import numpy as np
from mle_map import bernoulli_log_likelihood, bernoulli_mle, golden_section_max

flips = np.array([1, 1, 0, 1, 1, 1, 0, 1, 0, 1])      # 7 heads in 10
for p in [0.3, 0.5, 0.7, 0.9]:
    print(f"p={p}: likelihood={np.exp(bernoulli_log_likelihood(p, flips)):.7f}")

p_num = golden_section_max(lambda p: bernoulli_log_likelihood(p, flips), 1e-9, 1 - 1e-9)
print(f"numerical argmax = {p_num:.6f}, closed form k/n = {bernoulli_mle(flips)}")
```

Expected output:

```text
p=0.3: likelihood=0.0000750
p=0.5: likelihood=0.0009766
p=0.7: likelihood=0.0022236
p=0.9: likelihood=0.0004783
numerical argmax = 0.700000, closed form k/n = 0.7
```

Golden-section search (in `src/`) shrinks a bracket around the maximum of a one-peaked function; it knows nothing about calculus, yet it lands on k/n.

### Step 2: Gaussian MLE and the n versus n − 1 question

```python
from mle_map import gaussian_mle

rng = np.random.default_rng(0)
heights = rng.normal(loc=170.0, scale=8.0, size=50)   # true mu = 170, sigma^2 = 64
mu_hat, s2_hat = gaussian_mle(heights)
print(f"mu_hat = {mu_hat:.3f}, sigma2_hat (divide by n) = {s2_hat:.3f}")
print(f"np.var ddof=0: {np.var(heights):.3f}, ddof=1: {np.var(heights, ddof=1):.3f}")

# Bias of the MLE variance: average it over many samples of size 5.
samples = rng.normal(0.0, 1.0, size=(200_000, 5))
print(f"mean of MLE variance at n=5: {samples.var(axis=1).mean():.3f}  (theory (n-1)/n = 0.8)")
```

Expected output:

```text
mu_hat = 171.032, sigma2_hat (divide by n) = 53.130
np.var ddof=0: 53.130, ddof=1: 54.215
mean of MLE variance at n=5: 0.802  (theory (n-1)/n = 0.8)
```

The sample estimates differ from the true 170 and 64 because 50 points carry noise; that noise is the subject of the next chapter. The second line shows NumPy's default `np.var` is the MLE.

### Step 3: MAP for the coin, and how it fades into the MLE

```python
from mle_map import bernoulli_map

print("3 heads in 3:", bernoulli_mle([1, 1, 1]), "vs MAP Beta(2,2):", bernoulli_map([1, 1, 1], 2, 2))

rng = np.random.default_rng(1)
many = rng.random(10_000) < 0.3                       # a coin with p = 0.3
for n in [3, 30, 300, 3_000, 10_000]:
    x = many[:n]
    print(f"n={n:>6}: MLE={bernoulli_mle(x):.4f}  MAP Beta(10,10)={bernoulli_map(x, 10, 10):.4f}")
```

Expected output:

```text
3 heads in 3: 1.0 vs MAP Beta(2,2): 0.8
n=     3: MLE=0.3333  MAP Beta(10,10)=0.4762
n=    30: MLE=0.2667  MAP Beta(10,10)=0.3542
n=   300: MLE=0.3200  MAP Beta(10,10)=0.3302
n=  3000: MLE=0.3063  MAP Beta(10,10)=0.3075
n= 10000: MLE=0.2990  MAP Beta(10,10)=0.2994
```

A Beta(10, 10) prior is a strong belief in fairness (worth 18 pseudo-flips). At n = 3 it dominates; by n = 3,000 it barely matters.

### Step 4: shrinkage of a Gaussian mean

```python
from mle_map import gaussian_mean_map

x = heights[:5]
print(f"sample mean of 5 points: {x.mean():.3f}")
for tau2 in [1.0, 16.0, 1e6]:
    print(f"prior N(175, {tau2:g}): MAP = {gaussian_mean_map(x, 64.0, 175.0, tau2):.3f}")
```

Expected output:

```text
sample mean of 5 points: 170.325
prior N(175, 1): MAP = 174.661
prior N(175, 16): MAP = 172.403
prior N(175, 1e+06): MAP = 170.325
```

With prior variance 1 the prior precision (1) dominates the data precision (5/64 ≈ 0.08), so the estimate stays near 175. A nearly flat prior returns the sample mean.

### Step 5: ridge regression is MAP

```python
from mle_map import linreg_map, linreg_mle

rng = np.random.default_rng(4)
n, d, sigma2 = 20, 5, 4.0
X = rng.normal(size=(n, d))
w_true = np.array([3.0, -2.0, 0.0, 0.0, 1.0])
y = X @ w_true + rng.normal(0, np.sqrt(sigma2), size=n)

print("MLE (OLS):      ", np.round(linreg_mle(X, y), 3))
for tau2 in [10.0, 1.0, 0.1]:
    print(f"MAP tau^2={tau2:<5}:", np.round(linreg_map(X, y, sigma2, tau2), 3), f" lambda={sigma2 / tau2:g}")
```

Expected output:

```text
MLE (OLS):       [ 2.831 -2.415 -0.096  0.139  0.687]
MAP tau^2=10.0 : [ 2.776 -2.343 -0.068  0.109  0.669]  lambda=0.4
MAP tau^2=1.0  : [ 2.363 -1.868  0.084 -0.075  0.534]  lambda=4
MAP tau^2=0.1  : [ 0.986 -0.697  0.168 -0.267  0.158]  lambda=40
```

The tighter the prior around zero, the smaller the weight vector: its length ‖w‖ falls as λ grows. Individual weights need not shrink one by one (the third and fourth even grow in size at λ = 40), because ridge shrinks w along the principal directions of X, not coordinate by coordinate. The large true weights 3 and −2 are pulled hardest in absolute terms.

## Use it

SciPy fits distributions by maximum likelihood, and scikit-learn's `Ridge` is the MAP estimator from Derivation 5.

```python
from scipy import optimize, stats
from sklearn.linear_model import Ridge

# 1. scipy.stats.norm.fit returns the Gaussian MLE: (mean, sqrt of divide-by-n variance).
loc, scale = stats.norm.fit(heights)
print(f"scipy: loc={loc:.3f}, scale^2={scale**2:.3f}  ours: {mu_hat:.3f}, {s2_hat:.3f}")

# 2. Any likelihood: minimize the negative log-likelihood numerically.
def gaussian_nll(theta, x):
    mu, log_sigma = theta                 # optimize log sigma so sigma stays positive
    return -stats.norm.logpdf(x, mu, np.exp(log_sigma)).sum()
res = optimize.minimize(gaussian_nll, x0=[150.0, 1.0], args=(heights,))
print(f"optimize: mu={res.x[0]:.3f}, sigma^2={np.exp(res.x[1])**2:.3f}")

# 3. Ridge with alpha = sigma^2 / tau^2 and no intercept equals our MAP.
for tau2 in [10.0, 1.0, 0.1]:
    sk = Ridge(alpha=sigma2 / tau2, fit_intercept=False).fit(X, y).coef_
    assert np.allclose(sk, linreg_map(X, y, sigma2, tau2))
print("sklearn Ridge matches linreg_map for all three priors")
```

Expected output:

```text
scipy: loc=171.032, scale^2=53.130  ours: 171.032, 53.130
optimize: mu=171.032, sigma^2=53.130
sklearn Ridge matches linreg_map for all three priors
```

Notice the trick in part 2: we optimized log σ instead of σ. The MLE does not care how you parameterize (the MLE of σ is the square root of the MLE of σ²), so a reparameterization that removes a constraint is free.

## Common mistakes

- **Multiplying probabilities instead of adding logs.** The product of many small numbers underflows to 0 and every θ looks equally bad. Always work with log-likelihoods; libraries return `logpdf` for this reason.
- **Reading the likelihood as a probability of θ.** L(θ) = p(data | θ) is a function of θ but not a distribution over it. Only the posterior p(θ | data) is, and that needs a prior.
- **Trusting the MLE on tiny samples.** Zero events gives p̂ = 0, which makes log-loss infinite on the first test event. Smoothing (a MAP estimate) or more data fixes it.
- **Forgetting that MAP depends on the parameterization.** The mode of a density moves when you change variables (for example, from σ to log σ), because densities pick up a Jacobian factor. The MLE does not have this problem. MAP is also a single point: it throws away the uncertainty that the full posterior in [3.13](../13-bayesian-inference/README.md) keeps.
- **Applying ridge without scaling features.** The prior N(0, τ²I) says every weight has the same scale. If one feature is in metres and another in millimetres, that is false, and the penalty hits them unevenly. Standardize first.

## Summary

- Likelihood L(θ) = Π p(xᵢ | θ) is a function of the parameter with data fixed; maximize its log.
- Bernoulli MLE: p̂ = k/n. Gaussian MLE: μ̂ = x̄ and σ̂² = (1/n)Σ(xᵢ − x̄)², which is biased by a factor (n − 1)/n.
- MAP maximizes log-likelihood + log-prior. A Beta(a, b) prior adds a − 1 and b − 1 pseudo-counts; Beta(2, 2) gives Laplace smoothing (k + 1)/(n + 2).
- Least squares is Gaussian MLE; ridge regression is MAP with prior w ~ N(0, τ²I) and λ = σ²/τ². A Laplace prior gives the lasso.
- With lots of data the prior's influence fades and MAP approaches MLE.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Fisher, R. A. (1922). On the mathematical foundations of theoretical statistics. *Philosophical Transactions of the Royal Society A*, 222, 309–368. https://doi.org/10.1098/rsta.1922.0009
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 8.3 (parameter estimation: MLE and MAP) and Section 9.2.4 (MAP estimation as regularization). https://mml-book.github.io
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 6.2 (ridge and lasso) and its discussion of the Bayesian interpretation. https://www.statlearning.com
- SciPy documentation: `scipy.stats.rv_continuous.fit` (maximum likelihood fitting). https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rv_continuous.fit.html
