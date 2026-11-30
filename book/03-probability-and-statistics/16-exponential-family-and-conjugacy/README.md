# 3.16 The exponential family, sufficient statistics, and conjugate priors

> Track: **Deep** · Time: ~85 min · Prerequisites: [3.9 Estimation: MLE and MAP](../09-mle-and-map/README.md), [3.13 Bayesian inference](../13-bayesian-inference/README.md), [3.5 Common distributions](../05-common-distributions/README.md)
>
> You will be able to: write Bernoulli, Poisson, Gaussian and categorical distributions in canonical exponential-family form, state and prove the Fisher–Neyman factorization for the discrete case, show that the MLE is moment matching, and derive every standard conjugate update as "add the sufficient statistics to the prior's pseudo-counts".

**Origin.** Ronald Fisher introduced sufficient statistics in 1922 ([Fisher 1922](#references)). Edwin Pitman, Bernard Koopman and Georges Darmois showed independently in 1935 and 1936 that, under regularity conditions, only the exponential families have sufficient statistics whose size does not grow with the sample ([Koopman 1936](#references)). Howard Raiffa and Robert Schlaifer formalized conjugate priors in 1961 ([Raiffa and Schlaifer 1961](#references)). This chapter follows [Deisenroth, Faisal and Ong (2020), Section 6.6](#references).

## Why this matters

Logistic regression, Poisson regression and ordinary least squares look like three different models, but they share one structure: their likelihoods are in the exponential family, and that is why their gradients all have the form "(label minus prediction) times features". Softmax, the sigmoid, the log-sum-exp, the Beta–Binomial updates of [3.13](../13-bayesian-inference/README.md), the Gaussian prior-times-likelihood of [3.9](../09-mle-and-map/README.md) and many variational-inference formulas ([7.9](../../07-statistical-learning-theory/09-variational-inference/README.md)) are special cases of the same two ideas: a **sufficient statistic** that compresses the data without losing information about the parameter, and a **conjugate prior** whose update is just addition. Learning the general pattern once replaces memorizing a table of formulas.

## Intuition

Flip a coin n times and record the sequence, for instance 1, 0, 1, 1, 0. For estimating the head probability p, you only need the *count* of heads, 3. Once you know the count, the order carries no further information about p: every sequence with three heads in five flips is equally likely, whatever p is (probability 1/10 each). The count is a **sufficient statistic**: a function of the data that keeps everything the data say about the parameter.

For a Bernoulli model the log-likelihood of a sequence is (Σxᵢ) log p + (n − Σxᵢ) log(1 − p), a function of the data only through the count and linear in the statistic. Distributions whose log-density has this "parameter times statistic" structure form the **exponential family**. The structure has three payoffs: sufficient statistics of fixed size, a maximum likelihood estimate that just matches averages, and priors whose update is addition.

```mermaid
flowchart LR
    D["data x₁ … x_N"] -->|"sum the statistics φ(xᵢ)"| S["Σ φ(xᵢ), N"]
    P["prior pseudo-counts (χ, ν)"] --> U["add"]
    S --> U
    U --> Q["posterior pseudo-counts (χ + Σφ(xᵢ), ν + N)"]
```

## The idea, precisely

### Sufficient statistics and factorization

A statistic T(x) is **sufficient** for θ if the conditional distribution of the data given T(x) does not depend on θ. The **Fisher–Neyman factorization theorem**: T is sufficient if and only if the density factorizes as

```text
p(x | θ) = g(T(x), θ) · h(x),
```

where h does not involve θ and g depends on the data only through T(x). *Proof for discrete data.* Suppose the factorization holds. Then for any x with T(x) = t,

```text
P(X = x | T = t, θ) = p(x | θ) / Σ_{x′: T(x′) = t} p(x′ | θ) = g(t, θ)h(x) / (g(t, θ) Σ_{x′: T(x′)=t} h(x′)) = h(x) / Σ_{x′: T(x′)=t} h(x′),
```

which does not contain θ, so T is sufficient. Conversely, if T is sufficient, then p(x | θ) = P(X = x | T = t) · P(T = t | θ), where the first factor is free of θ (take it as h(x)) and the second depends on x only through t = T(x) (take it as g). ∎

For N independent Bernoulli(p) observations T = Σxᵢ is sufficient: p(x | p) = p^T (1 − p)^(N−T), so g(T, p) = p^T(1 − p)^(N−T) and h = 1. For N independent Gaussians with unknown mean and variance the pair (Σxᵢ, Σxᵢ²) is sufficient, because the likelihood depends on the data only through these two sums.

### The canonical form

A distribution is in the **exponential family** if its density can be written

```text
p(x | θ) = h(x) · exp( ⟨θ, φ(x)⟩ − A(θ) ).
```

Here θ is the vector of **natural parameters**, φ(x) the vector of **sufficient statistics** (the statistics that appear in the exponent), h(x) ≥ 0 the base measure and A(θ) = log ∫ h(x) exp(⟨θ, φ(x)⟩) dx the **log-partition function** that makes the density integrate to 1. Four standard members (derivations in Step 2):

| Distribution | Natural parameter θ | φ(x) | A(θ) | h(x) |
| --- | --- | --- | --- | --- |
| Bernoulli(p) | log(p/(1 − p)) (the logit) | x | log(1 + e^θ) | 1 |
| Poisson(λ) | log λ | x | e^θ | 1/x! |
| Gaussian(μ, σ²) | (μ/σ², −1/(2σ²)) | (x, x²) | −θ₁²/(4θ₂) − ½ log(−2θ₂) | 1/√(2π) |
| Categorical (K classes, one-hot φ) | θₖ = log(pₖ/p_K), k < K | (1[x=1], …, 1[x=K−1]) | log(1 + Σₖ e^{θₖ}) | 1 |

Reading the Bernoulli row backwards: from θ = log(p/(1 − p)), p = 1/(1 + e^{−θ}), **the sigmoid is the inverse of the logit**, and for the categorical the inverse map is the softmax. Other members include the Binomial (fixed n), the Exponential, the Gamma and Beta distributions, and the Dirichlet. A distribution whose support depends on the parameter, such as Uniform(0, θ), is not in the family.

### Derivatives of the log-partition function

Differentiating A(θ) = log ∫ h exp(⟨θ, φ⟩) dx gives

```text
∇A(θ)  = ∫ φ(x) h(x) exp(⟨θ, φ⟩ − A) dx = E[φ(x)]
∇²A(θ) = E[φ φᵀ] − E[φ] E[φ]ᵀ = Cov[φ(x)]
```

(the first line differentiates the log of the integral; the second differentiates once more). So the gradient of A is the **mean of the sufficient statistics**, and the Hessian is their covariance, which is positive semidefinite: **A is convex**. Consequently the log-likelihood of N iid observations,

```text
ℓ(θ) = Σᵢ log h(xᵢ) + ⟨θ, Σᵢ φ(xᵢ)⟩ − N A(θ),
```

is concave in θ, and setting its gradient to zero gives the maximum likelihood estimate:

```text
Σᵢ φ(xᵢ) − N ∇A(θ̂) = 0     ⇔     E_{θ̂}[φ(x)] = (1/N) Σᵢ φ(xᵢ).
```

**The MLE is moment matching:** choose the parameters so that the model's expected sufficient statistics equal the empirical averages. For the Bernoulli this says p̂ = fraction of ones; for the Poisson, λ̂ = sample mean; for the Gaussian, μ̂ = sample mean and σ̂² + μ̂² = mean of xᵢ² (the 1/N variance).

### Conjugate priors for exponential families

Because the likelihood of N observations is ∏h(xᵢ) · exp(⟨θ, Σφ(xᵢ)⟩ − NA(θ)), a prior of the same shape in θ,

```text
p(θ | χ, ν) ∝ exp( ⟨θ, χ⟩ − ν A(θ) ),
```

multiplies with the likelihood into a posterior of the same shape with the parameters (χ, ν) replaced by

```text
χ′ = χ + Σᵢ φ(xᵢ),        ν′ = ν + N.
```

So the prior acts like ν earlier observations whose statistics add up to χ ("pseudo-counts"), and updating is addition. The familiar pairs are instances (here the parameterization is the usual one, not the natural one):

| Likelihood | Parameter | Conjugate prior | Update after data x₁ … x_N |
| --- | --- | --- | --- |
| Bernoulli / Binomial | p | Beta(a, b) | a + #successes, b + #failures |
| Poisson | rate λ | Gamma(α, rate β) | α + Σxᵢ, β + N |
| Exponential | rate λ | Gamma(α, rate β) | α + N, β + Σxᵢ |
| Normal, known variance σ² | mean μ | Normal(μ₀, τ²) | precision 1/τ² + N/σ², mean = precision-weighted average of μ₀ and x̄ |
| Normal, known mean m | variance σ² | Inverse-Gamma(α, β) | α + N/2, β + ½Σ(xᵢ − m)² |
| Categorical / Multinomial | probabilities p | Dirichlet(α) | α + class counts |
| Multivariate normal, known mean | covariance Σ | Inverse-Wishart(Ψ, ν) | Ψ + Σ(xᵢ − m)(xᵢ − m)ᵀ, ν + N |

The Beta row is the update of [3.13](../13-bayesian-inference/README.md), the Normal row is the MAP of [3.9](../09-mle-and-map/README.md) in precision form. When both the mean and variance of a Gaussian are unknown, the conjugate prior is the Normal–Inverse-Gamma (joint over μ and σ²), which follows the same recipe.

### Why only these, and where GLMs come from

The **Pitman–Koopman–Darmois theorem** says that, among distributions with a support that does not depend on θ, only exponential families have a sufficient statistic whose dimension stays fixed as N grows. That is the deep reason the conjugate trick above works: the data are summarized by (Σφ(xᵢ), N), a fixed-size object.

A **generalized linear model** puts a linear function of the inputs into the natural parameter, θᵢ = wᵀxᵢ, with y given x in an exponential family. The log-likelihood is then Σ [yᵢ wᵀxᵢ − A(wᵀxᵢ)] (up to terms without w), and by the derivative formula

```text
∇_w ℓ(w) = Σᵢ ( yᵢ − E[y | xᵢ] ) xᵢ        (for φ(y) = y),
```

"residual times features" for every canonical-link GLM: linear regression (Gaussian with known variance), logistic regression (Bernoulli, θ = logit p) and Poisson regression (θ = log λ) differ only in how E[y | x] depends on wᵀx. The negative log-likelihood is convex in w, so gradient descent or Newton's method finds the global optimum.

## Build it

The code is in [`src/expfamily.py`](src/expfamily.py): one small class per family with `suff_stat`, `log_base`, `log_partition` and the inverse mean map, plus the conjugate updaters.

### Step 1: the count is sufficient

```python
import numpy as np
from scipy import stats
from math import comb
from expfamily import sufficient_statistic_check

print("P(sequence 1,1,0,0,0 | sum = 2), p = 0.1, 0.5, 0.9:", np.round(sufficient_statistic_check(5, 2, [0.1, 0.5, 0.9]), 6))
print("1 / C(5, 2) =", 1 / comb(5, 2))
```

Expected output:

```text
P(sequence 1,1,0,0,0 | sum = 2), p = 0.1, 0.5, 0.9: [0.1 0.1 0.1]
1 / C(5, 2) = 0.1
```

Given the number of heads, every arrangement is equally likely, whatever p is, so the order carries no information about p.

### Step 2: canonical forms against SciPy

```python
from expfamily import Bernoulli, Categorical, Gaussian1D, Poisson

xs_b, xs_p = np.array([0, 1, 1, 0, 1]), np.arange(0, 8)
p_b, lam = 0.3, 2.5
print("Bernoulli  :", np.allclose(Bernoulli().log_pdf(xs_b, [np.log(p_b / (1 - p_b))]), stats.bernoulli(p_b).logpmf(xs_b)))
print("Poisson    :", np.allclose(Poisson().log_pdf(xs_p, [np.log(lam)]), stats.poisson(lam).logpmf(xs_p)))
mu, s2 = 1.5, 2.0
xs_g = np.linspace(-3, 5, 7)
G = Gaussian1D()
th_g = G.to_natural(mu, s2)
print("Gaussian   :", np.allclose(G.log_pdf(xs_g, th_g), stats.norm(mu, np.sqrt(s2)).logpdf(xs_g)), " natural parameters:", th_g, " back:", G.from_natural(th_g))
pk = np.array([0.2, 0.5, 0.3])
C3 = Categorical(3)
th_c = np.log(pk[:2] / pk[2])
print("Categorical:", np.allclose(np.exp(C3.log_pdf(np.arange(3), th_c)), pk), " sigmoid(logit p) = p:", np.isclose(1 / (1 + np.exp(-np.log(p_b / (1 - p_b)))), p_b))
```

Expected output:

```text
Bernoulli  : True
Poisson    : True
Gaussian   : True  natural parameters: [ 0.75 -0.25]  back: (1.5, 2.0)
Categorical: True  sigmoid(logit p) = p: True
```

### Step 3: the derivatives of A are the mean and covariance of the statistics

```python
th = G.to_natural(1.5, 2.0)
print("grad A(theta) =", np.round(G.grad_log_partition(th), 4), "  E[x], E[x^2] =", 1.5, 2.0 + 1.5**2)
H = G.hess_log_partition(th)
print("Hessian A    =", np.round(H, 2).tolist(), " Cov[(x, x^2)] =", [[2.0, 6.0], [6.0, 26.0]])
print("Hessian is positive definite (A convex):", bool(np.all(np.linalg.eigvalsh(H) > 0)))

P = Poisson()
th_p = np.log(2.5)
print("Poisson: grad A =", round(float(P.grad_log_partition([th_p])[0]), 4), " Hessian =", round(float(P.hess_log_partition([th_p])[0, 0]), 3), " (both equal the rate 2.5)")
Bn = Bernoulli()
th_b = np.log(0.3 / 0.7)
print("Bernoulli: grad A =", round(float(Bn.grad_log_partition([th_b])[0]), 4), " Hessian =", round(float(Bn.hess_log_partition([th_b])[0, 0]), 3), " (p, p(1 - p) = 0.3, 0.21)")
```

Expected output:

```text
grad A(theta) = [1.5  4.25]   E[x], E[x^2] = 1.5 4.25
Hessian A    = [[2.0, 6.0], [6.0, 26.0]]  Cov[(x, x^2)] = [[2.0, 6.0], [6.0, 26.0]]
Hessian is positive definite (A convex): True
Poisson: grad A = 2.5  Hessian = 2.5  (both equal the rate 2.5)
Bernoulli: grad A = 0.3  Hessian = 0.21  (p, p(1 - p) = 0.3, 0.21)
```

### Step 4: the MLE is moment matching

```python
rs = np.random.default_rng(0)
data_p = rs.poisson(3.2, size=500)
th_hat = Poisson().mle(data_p)
print("Poisson MLE: exp(theta_hat) =", round(float(np.exp(th_hat[0])), 4), " sample mean =", round(float(data_p.mean()), 4))

data_g = rs.normal(2.0, 1.5, size=500)
mu_hat, s2_hat = G.from_natural(G.mle(data_g))
mu_sp, sd_sp = stats.norm.fit(data_g)
print("Gaussian MLE: mu, sigma^2 =", round(mu_hat, 4), round(s2_hat, 4), " scipy norm.fit:", round(float(mu_sp), 4), round(float(sd_sp**2), 4))

data_b = rs.random(400) < 0.35
p_hat = 1 / (1 + np.exp(-Bernoulli().mle(data_b.astype(float))[0]))
print("Bernoulli MLE p =", round(float(p_hat), 4), " fraction of ones =", round(float(data_b.mean()), 4))
th_hat2 = Categorical(3).mle(rs.choice(3, size=600, p=[0.2, 0.5, 0.3]))
e = np.exp(th_hat2)
print("Categorical MLE probabilities (softmax of theta with the last logit 0):", np.round(np.append(e, 1) / (1 + e.sum()), 3))
```

Expected output:

```text
Poisson MLE: exp(theta_hat) = 3.202  sample mean = 3.202
Gaussian MLE: mu, sigma^2 = 1.9013 2.1942  scipy norm.fit: 1.9013 2.1942
Bernoulli MLE p = 0.335  fraction of ones = 0.335
Categorical MLE probabilities (softmax of theta with the last logit 0): [0.192 0.508 0.3  ]
```

### Step 5: conjugate updates against a grid posterior

For each pair, compute the posterior on a fine grid (prior times likelihood, normalized; the method of [3.13](../13-bayesian-inference/README.md)) and compare with the closed form.

```python
from expfamily import (beta_bernoulli, dirichlet_categorical, gamma_exponential, gamma_poisson,
                       inverse_gamma_normal_variance, inverse_wishart_normal, normal_normal)

def grid_post(grid, log_prior, log_lik):
    lp = log_prior + log_lik
    w = np.exp(lp - lp.max())
    return w / np.trapezoid(w, grid)

rs = np.random.default_rng(1)
# Beta-Bernoulli
x = (rs.random(30) < 0.4).astype(int)
g = np.linspace(1e-4, 1 - 1e-4, 20001)
a1, b1 = beta_bernoulli(2.0, 3.0, x)
gp = grid_post(g, stats.beta(2, 3).logpdf(g), x.sum() * np.log(g) + (len(x) - x.sum()) * np.log1p(-g))
print("Beta-Bernoulli    max density difference:", f"{np.abs(gp - stats.beta(a1, b1).pdf(g)).max():.1e}", " (a, b) =", (a1, b1))
# Gamma-Poisson
y = rs.poisson(4.0, size=25)
g = np.linspace(1e-3, 12, 20001)
al, be = gamma_poisson(2.0, 1.0, y)
gp = grid_post(g, stats.gamma(2, scale=1).logpdf(g), stats.poisson.logpmf(y[:, None], g).sum(axis=0))
print("Gamma-Poisson     max density difference:", f"{np.abs(gp - stats.gamma(al, scale=1 / be).pdf(g)).max():.1e}", " (alpha, beta) =", (al, be))
# Gamma-Exponential
z = rs.exponential(1 / 1.7, size=40)
g = np.linspace(1e-3, 8, 20001)
al, be = gamma_exponential(2.0, 1.0, z)
gp = grid_post(g, stats.gamma(2, scale=1).logpdf(g), (len(z) * np.log(g) - g * z.sum()))
print("Gamma-Exponential max density difference:", f"{np.abs(gp - stats.gamma(al, scale=1 / be).pdf(g)).max():.1e}")
# Normal-Normal (known variance)
v = rs.normal(1.0, 2.0, size=20)
g = np.linspace(-6, 8, 20001)
m_n, v_n = normal_normal(0.0, 4.0, 4.0, v)
gp = grid_post(g, stats.norm(0, 2).logpdf(g), stats.norm.logpdf(v[:, None], g, 2.0).sum(axis=0))
print("Normal-Normal     max density difference:", f"{np.abs(gp - stats.norm(m_n, np.sqrt(v_n)).pdf(g)).max():.1e}", " posterior mean, variance =", (round(m_n, 4), round(v_n, 4)))
# Inverse-Gamma for a variance with known mean
w_ = rs.normal(0.5, 1.3, size=30)
g = np.linspace(0.2, 8, 20001)
al, be = inverse_gamma_normal_variance(3.0, 2.0, 0.5, w_)
gp = grid_post(g, stats.invgamma(3, scale=2).logpdf(g), stats.norm.logpdf(w_[:, None], 0.5, np.sqrt(g)).sum(axis=0))
print("InvGamma-Normal   max density difference:", f"{np.abs(gp - stats.invgamma(al, scale=be).pdf(g)).max():.1e}")
# Inverse-Wishart in one dimension is an Inverse-Gamma with alpha = nu / 2, beta = Psi / 2
Psi1, nu1 = inverse_wishart_normal(np.array([[4.0]]), 6.0, [0.5], w_[:, None])
print("Inverse-Wishart (d = 1) matches InvGamma:", bool(np.isclose(Psi1[0, 0] / 2, be) and np.isclose(nu1 / 2, al)))
# Dirichlet-Categorical
cat = rs.choice(3, size=50, p=[0.2, 0.5, 0.3])
print("Dirichlet update:", dirichlet_categorical([1.0, 1.0, 1.0], cat, 3), " counts:", np.bincount(cat, minlength=3))
```

Expected output:

```text
Beta-Bernoulli    max density difference: 3.8e-14  (a, b) = (13.0, 22.0)
Gamma-Poisson     max density difference: 1.8e-13  (alpha, beta) = (102.0, 26.0)
Gamma-Exponential max density difference: 6.4e-14
Normal-Normal     max density difference: 1.8e-14  posterior mean, variance = (0.7509, 0.1905)
InvGamma-Normal   max density difference: 1.1e-11
Inverse-Wishart (d = 1) matches InvGamma: True
Dirichlet update: [18. 22. 13.]  counts: [17 21 12]
```

In every case the grid and the closed form agree to the accuracy of the grid; the "update" is addition of sufficient statistics to the prior's parameters.

### Step 6: a canonical-link GLM, "residual times features"

```python
from sklearn.linear_model import PoissonRegressor

rs = np.random.default_rng(2)
X = np.column_stack([np.ones(400), rs.normal(size=400), rs.normal(size=400)])
w_true = np.array([0.3, 0.5, -0.4])
y = rs.poisson(np.exp(X @ w_true))

def nll(w):
    return float(np.sum(np.exp(X @ w) - y * (X @ w)))        # negative log-likelihood up to constants

def grad(w):
    return X.T @ (np.exp(X @ w) - y)                           # sum of (E[y|x] - y) x

w = np.zeros(3)
for _ in range(12):                                            # Newton: Hessian = X^T diag(E[y|x]) X
    H = X.T @ (np.exp(X @ w)[:, None] * X)
    w = w - np.linalg.solve(H, grad(w))
print("gradient at the Newton solution:", np.round(grad(w), 6) + 0.0)
sk = PoissonRegressor(alpha=0.0, tol=1e-12, max_iter=1000).fit(X[:, 1:], y)
print("Newton weights:", np.round(w, 4), "  sklearn:", np.round(np.r_[sk.intercept_, sk.coef_], 4))
num = np.array([(nll(w + e) - nll(w - e)) / 2e-6 for e in 1e-6 * np.eye(3)])
print("analytic gradient matches finite differences at w = 0.1:", np.allclose(grad(np.full(3, 0.1)), np.array([(nll(np.full(3, 0.1) + e) - nll(np.full(3, 0.1) - e)) / 2e-6 for e in 1e-6 * np.eye(3)]), rtol=1e-5))
```

Expected output:

```text
gradient at the Newton solution: [0. 0. 0.]
Newton weights: [ 0.3735  0.4515 -0.3619]   sklearn: [ 0.3735  0.4515 -0.3619]
analytic gradient matches finite differences at w = 0.1: True
```

### Step 7: Poisson regression on counts

Counts (rentals per hour, calls per day, clicks per page) are non-negative integers whose spread grows with their level. A straight-line model fits them badly for two reasons: it can predict a negative count, and it assumes the noise has the same size everywhere. The Poisson GLM with its canonical log link, log E[y | x] = xᵀβ, has neither problem. The prediction E[y | x] = exp(xᵀβ) is positive, and the variance equals the mean.

The log link makes the coefficients multiplicative: adding 1 to xⱼ multiplies the expected count by e^{βⱼ}. A coefficient of 0.30 means about 35% more events. For a categorical variable such as the hour of the day, **sum coding** ([5.5](../../05-data-science/05-feature-engineering/README.md)) gives each level a coefficient measured against the average level instead of an arbitrary baseline: the columns are +1 for the level, −1 for the last level, and the last level's own effect is minus the sum of the others.

Fitting uses Newton's method from Step 6 in a form called **iteratively reweighted least squares** (IRLS). With the current mean μᵢ, the Hessian is XᵀWX with W = diag(μ), and one Newton step is the solution of a weighted least-squares problem with response zᵢ = ηᵢ + (yᵢ − μᵢ)/μᵢ, where η = Xβ. A handful of iterations converge. The code is in [`poisson_glm.py`](src/poisson_glm.py). Data: 8,000 simulated hours of bike rentals, with a commuting-hours curve, a seasonal curve, weather (clear, cloudy, rain) and temperature.

```python
import statsmodels.api as sm
from poisson_glm import (binned_variance_check, pearson_dispersion, poisson_irls, quasi_poisson_se,
                         rental_design, simulate_rentals)

rent = simulate_rentals(8000, seed=7)
Xr, yr = rental_design(rent), rent["y"]
print(f"rows {len(yr)}, mean count {yr.mean():.1f}, range {yr.min()} to {yr.max()}")

ols_coef = np.linalg.lstsq(Xr, yr, rcond=None)[0]
ols_pred = Xr @ ols_coef
fit_p = poisson_irls(Xr, yr)
print(f"negative predictions: OLS {(ols_pred < 0).sum()}, Poisson {(fit_p.mu < 0).sum()}")

edges = np.quantile(ols_pred, np.linspace(0, 1, 6))
bin_of = np.clip(np.searchsorted(edges, ols_pred, side="right") - 1, 0, 4)
print("OLS residual sd by fitted-value fifth:", [round(float((yr - ols_pred)[bin_of == k].std()), 1) for k in range(5)])
print("   mean fitted value in those fifths:", [round(float(ols_pred[bin_of == k].mean()), 1) for k in range(5)])
```

Expected output:

```text
rows 8000, mean count 35.0, range 0 to 280
negative predictions: OLS 1166, Poisson 0
OLS residual sd by fitted-value fifth: [8.3, 5.9, 7.8, 9.6, 20.6]
   mean fitted value in those fifths: [-6.6, 14.7, 33.9, 54.1, 78.9]
```

The straight line predicts a negative number of rentals for about one hour in seven (the quiet ones), and its residual spread rises from about 6 in the second fifth to about 21 in the top fifth, a funnel that breaks the classical standard errors, as in Step 3 of [3.12](../12-regression-inference/README.md). Now the Poisson fit: our IRLS against `statsmodels.GLM`, the multiplicative effects, and the mean–variance check.

```python
ref_p = sm.GLM(yr, Xr, family=sm.families.Poisson()).fit()
print(f"IRLS iterations: {fit_p.n_iter}; max |coef - statsmodels| = {np.abs(fit_p.coef - ref_p.params).max():.1e}; "
      f"max |se - statsmodels| = {np.abs(fit_p.se - ref_p.bse).max():.1e}")

b_w = fit_p.coef[35:37]                                  # sum-coded weather columns
w_eff = np.r_[b_w, -b_w.sum()]
print(f"temperature: +10 degrees multiplies the mean by {np.exp(fit_p.coef[-1]):.3f} (truth {np.exp(0.3):.3f})")
print(f"cloudy vs clear x{np.exp(w_eff[1] - w_eff[0]):.3f} (truth {np.exp(-0.25):.3f}); "
      f"rain vs clear x{np.exp(w_eff[2] - w_eff[0]):.3f} (truth {np.exp(-0.9):.3f})")

print("fitted mean vs mean squared residual by tenth of the fitted mean (Poisson says they agree):")
for m_k, v_k in binned_variance_check(fit_p.mu, yr):
    print(f"  {m_k:7.2f}  {v_k:7.2f}")
print(f"Pearson dispersion chi2/df = {pearson_dispersion(yr, fit_p.mu, Xr.shape[1]):.3f}")
```

Expected output:

```text
IRLS iterations: 5; max |coef - statsmodels| = 1.8e-14; max |se - statsmodels| = 5.0e-11
temperature: +10 degrees multiplies the mean by 1.350 (truth 1.350)
cloudy vs clear x0.779 (truth 0.779); rain vs clear x0.405 (truth 0.407)
fitted mean vs mean squared residual by tenth of the fitted mean (Poisson says they agree):
     3.28     3.59
     5.52     5.31
     8.08     7.85
    11.80    11.46
    18.87    17.71
    29.13    28.30
    39.57    36.74
    52.61    53.64
    71.54    71.20
   109.58   117.08
Pearson dispersion chi2/df = 0.998
```

The coefficients are recovered with the standard errors statsmodels reports, the multipliers land on their true values, and in every tenth of the fitted range the squared residual is close to the mean, the signature of Poisson noise.

**Exposure and offsets.** Counts often come from observation windows of different length: a store counted for 3 hours versus 30. The model for the *rate* per unit exposure is log(rate) = xᵀβ, so the count has log E[y] = log(exposure) + xᵀβ. The term log(exposure) enters with its coefficient fixed at 1 and is called an **offset**. Leaving it out lets exposure hide inside the noise and bends the other coefficients.

```python
rng_o = np.random.default_rng(0)
n_o = 3000
x_o = rng_o.normal(size=n_o)
hours_obs = rng_o.uniform(1, 24, n_o)
y_o = rng_o.poisson(hours_obs * np.exp(-1.0 + 0.5 * x_o))          # rate per hour exp(-1 + 0.5 x)
X_o = np.column_stack([np.ones(n_o), x_o])
with_off = poisson_irls(X_o, y_o, offset=np.log(hours_obs))
no_off = poisson_irls(X_o, y_o)
ref_off = sm.GLM(y_o, X_o, family=sm.families.Poisson(), offset=np.log(hours_obs)).fit()
print("true (intercept, slope) = (-1.0, 0.5)")
print("with offset:   ", np.round(with_off.coef, 3), " statsmodels:", np.round(ref_off.params, 3))
print("without offset:", np.round(no_off.coef, 3), f"  dispersion {pearson_dispersion(y_o, no_off.mu, 2):.1f} vs {pearson_dispersion(y_o, with_off.mu, 2):.2f}")
```

Expected output:

```text
true (intercept, slope) = (-1.0, 0.5)
with offset:    [-0.986  0.494]  statsmodels: [-0.986  0.494]
without offset: [1.537 0.51 ]   dispersion 2.4 vs 0.98
```

The offset model recovers the per-hour rate. Without it the intercept absorbs an average exposure, and the Pearson dispersion jumps from 0.98 to 2.4 because the unmodelled exposure acts as extra noise.

## Use it

SciPy and scikit-learn already implement the families and the GLMs; the only new idea is the shared structure.

```python
from sklearn.linear_model import LogisticRegression

Xl = X[:, 1:]
yl = (rs.random(400) < 1 / (1 + np.exp(-(0.4 + Xl @ np.array([1.0, -1.0]))))).astype(int)
lr = LogisticRegression(C=1e8, tol=1e-10, max_iter=2000).fit(Xl, yl)
Xa = np.column_stack([np.ones(400), Xl])
wl = np.r_[lr.intercept_, lr.coef_.ravel()]
resid = yl - 1 / (1 + np.exp(-Xa @ wl))
print("logistic regression: sum of (y - p) x at the fit:", np.round(Xa.T @ resid, 4) + 0.0, " (the same 'residual times features' condition)")

for name, dist, params in [("Poisson", stats.poisson, (2.5,)), ("Bernoulli", stats.bernoulli, (0.3,)), ("Gamma", stats.gamma, (3.0,))]:
    print(f"{name:9s} scipy mean/variance:", np.round(dist.stats(*params), 4))
```

Expected output:

```text
logistic regression: sum of (y - p) x at the fit: [0. 0. 0.]  (the same 'residual times features' condition)
Poisson   scipy mean/variance: [2.5 2.5]
Bernoulli scipy mean/variance: [0.3  0.21]
Gamma     scipy mean/variance: [3. 3.]
```

### Overdispersion, and a table of GLM families

A GLM is a choice of distribution for y (which fixes the variance function V(μ)) and a link for the mean. The common ones:

| Family | Typical link | Variance V(μ) | Typical use |
| --- | --- | --- | --- |
| Gaussian | identity | 1 (times σ²) | continuous, symmetric noise; plain linear regression |
| Bernoulli / binomial | logit | μ(1 − μ) | yes/no outcomes, proportions ([6.5](../../06-classical-ml/05-logistic-regression/README.md)) |
| Poisson | log | μ | counts with variance about equal to the mean |
| Gamma | log | μ² | positive, right-skewed amounts: costs, durations |
| Negative binomial | log | μ + αμ² | counts whose variance exceeds the mean |

Real counts are often **overdispersed**: more variable than a Poisson with the fitted mean, because unmeasured differences between rows add variance. The check is the Pearson dispersion, χ²/df = Σ(yᵢ − μ̂ᵢ)²/μ̂ᵢ divided by n − p, which sits near 1 for Poisson data. When it is well above 1 the coefficients are usually still fine, but the Poisson standard errors are too small and the p-values too optimistic. Two remedies: **quasi-Poisson** keeps the Poisson coefficients and multiplies every standard error by √dispersion, or a **negative binomial** model gives the variance its own parameter α. Below, the same covariates generate counts with negative-binomial noise (variance μ + μ²/2, so α = 0.5).

```python
rent_nb = simulate_rentals(8000, seed=7, nb_size=2.0)
yn = rent_nb["y"]
fit_nb_poisson = poisson_irls(Xr, yn)
disp_nb = pearson_dispersion(yn, fit_nb_poisson.mu, Xr.shape[1])
print(f"Pearson dispersion: Poisson data {pearson_dispersion(yr, fit_p.mu, Xr.shape[1]):.2f}, negative-binomial data {disp_nb:.2f}")

qse = quasi_poisson_se(fit_nb_poisson, yn)
ref_q = sm.GLM(yn, Xr, family=sm.families.Poisson()).fit(scale="X2")
print("temperature coefficient:", round(fit_nb_poisson.coef[-1], 4), "(truth 0.3)")
print(f"its standard error: Poisson {fit_nb_poisson.se[-1]:.4f}, quasi-Poisson {qse[-1]:.4f} "
      f"= Poisson x sqrt({disp_nb:.2f}); statsmodels scale='X2' gives {ref_q.bse[-1]:.4f}")

nb_model = sm.NegativeBinomial(yn, Xr).fit(disp=0, maxiter=200)
print(f"negative binomial: alpha = {nb_model.params[-1]:.3f} (truth 0.5), temperature {nb_model.params[-2]:.4f} "
      f"with se {nb_model.bse[-2]:.4f}")
```

Expected output:

```text
Pearson dispersion: Poisson data 1.00, negative-binomial data 17.23
temperature coefficient: 0.3046 (truth 0.3)
its standard error: Poisson 0.0024, quasi-Poisson 0.0100 = Poisson x sqrt(17.23); statsmodels scale='X2' gives 0.0100
negative binomial: alpha = 0.483 (truth 0.5), temperature 0.2986 with se 0.0106
```

The dispersion is far from 1 for the negative-binomial data, and the Poisson standard error is about four times too small. Quasi-Poisson repairs the standard error (it matches statsmodels' `scale="X2"`), and the negative-binomial model recovers its dispersion parameter and gives almost the same standard error for the coefficient. Its advantage is a full probability model, so it also gives sensible predictive distributions and likelihood-based comparisons. `sm.GLM(..., family=sm.families.NegativeBinomial(alpha=0.5))` fits the same model when α is known.

## Common mistakes

- **Mixing up natural and usual parameters.** The Bernoulli's natural parameter is the logit, not p; the Gaussian's is (μ/σ², −1/(2σ²)). Moment matching holds for E[φ] in terms of the natural parameter; say which parameterization you are in.
- **Forgetting the base measure h(x).** It does not affect the MLE or the conjugate update, but it matters when you evaluate the density (the 1/x! in the Poisson).
- **Calling a distribution exponential-family when its support depends on the parameter.** Uniform(0, θ) has a fixed-size sufficient statistic (the maximum) but is not in the family, and the Pitman–Koopman–Darmois theorem needs the support not to move.
- **Reading the conjugate update as magic.** It is only addition of sufficient statistics: if you can write the likelihood as exp(θ·T − NA(θ)), you can write the posterior.
- **Treating a conjugate prior as the right prior.** Conjugacy is a computational convenience. A Beta prior is fine for a coin; for a high-dimensional model, conjugacy may force a prior you do not believe, and sampling ([7.8](../../07-statistical-learning-theory/08-mcmc/README.md)) or variational methods are used instead.

## Summary

- A sufficient statistic keeps all the information about θ; Fisher–Neyman: T is sufficient iff p(x | θ) = g(T(x), θ)h(x).
- Exponential family: p(x | θ) = h(x) exp(⟨θ, φ(x)⟩ − A(θ)). Bernoulli has θ = logit p (inverse: sigmoid), Poisson θ = log λ, Gaussian θ = (μ/σ², −1/(2σ²)), the categorical's inverse map is the softmax.
- ∇A = E[φ] and ∇²A = Cov[φ] ⪰ 0, so A is convex, the log-likelihood is concave, and the MLE matches the model's expected statistics to the empirical average.
- A conjugate prior exp(⟨θ, χ⟩ − νA(θ)) updates by (χ + Σφ(xᵢ), ν + N): Beta–Bernoulli, Gamma–Poisson, Gamma–Exponential, Normal–Normal, Inverse-Gamma–Normal variance, Dirichlet–Categorical, Inverse-Wishart–Normal covariance.
- Only exponential families have fixed-size sufficient statistics (Pitman–Koopman–Darmois); canonical-link GLMs have gradient Σ(yᵢ − E[y | xᵢ])xᵢ.
- A Poisson GLM (log link) models counts as E[y | x] = exp(xᵀβ): positive predictions, variance equal to the mean, and e^β is a multiplicative effect. It is fitted by IRLS (Newton's method as weighted least squares), which matches `statsmodels.GLM(family=Poisson())`; an offset log(exposure) turns counts into rates.
- Overdispersion (Pearson χ²/df well above 1) makes Poisson standard errors too small; quasi-Poisson multiplies them by √dispersion, and a negative binomial model (variance μ + αμ²) fits the extra variance directly. Gaussian, Bernoulli, Poisson, Gamma and negative binomial differ in their variance functions V(μ).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Fisher, R. A. (1922). On the mathematical foundations of theoretical statistics. *Philosophical Transactions of the Royal Society A*, 222, 309–368. https://doi.org/10.1098/rsta.1922.0009
- Koopman, B. O. (1936). On distributions admitting a sufficient statistic. *Transactions of the American Mathematical Society*, 39, 399–409. https://doi.org/10.1090/S0002-9947-1936-1501854-3
- Raiffa, H., Schlaifer, R. (1961). *Applied Statistical Decision Theory*. Harvard Business School, Boston.
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Sections 6.6.1 (sufficient statistics), 6.6.2 (exponential family) and 6.6.3 (conjugacy).
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Section 2.4 (the exponential family) and Section 4.3.6 (canonical link functions).
- Murphy, K. P. (2012). *Machine Learning: A Probabilistic Perspective*. MIT Press. Chapter 9 (generalized linear models and the exponential family).
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 4.6 and 4.7 (Poisson regression, generalized linear models and the bikeshare data's lessons: negative predictions, mean-variance relation, the log link). https://www.statlearning.com
- McCullagh, P., Nelder, J. A. (1989). *Generalized Linear Models*, 2nd ed. Chapman and Hall. Chapter 6 (counts, offsets) and Section 10.5 (overdispersion and quasi-likelihood).
