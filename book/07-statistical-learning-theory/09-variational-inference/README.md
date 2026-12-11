# 7.9 Variational inference

> Track: **Deep** · Time: ~80 min · Prerequisites: [7.5 EM and Gaussian mixture models](../05-em-and-gaussian-mixtures/README.md), [3.13 Bayesian inference](../../03-probability-and-statistics/13-bayesian-inference/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md), [7.8 Markov chain Monte Carlo](../08-mcmc/README.md)
>
> You will be able to: derive the evidence lower bound (ELBO), derive and run mean-field coordinate ascent (CAVI) on a conjugate model and compare it with the exact posterior, explain why mean-field underestimates variance and why the direction of the KL divergence matters, and compute reparameterization gradients and check them against autograd.

**Origin.** Variational ideas for inference come from statistical physics (mean-field theory). [Hinton and van Camp 1993](#references) used a factorized Gaussian over neural-network weights to minimize a description length, which amounts to maximizing the ELBO. [Jordan, Ghahramani, Jaakkola and Saul 1999](#references) presented variational methods for graphical models to the machine-learning community. [Kingma and Welling 2014](#references) and [Rezende, Mohamed and Wierstra 2014](#references) introduced the reparameterization gradient that made variational inference work with neural networks. [Blei, Kucukelbir and McAuliffe 2017](#references) is the standard review.

## Why this matters

MCMC ([7.8](../08-mcmc/README.md)) is asymptotically exact but slow: every posterior summary needs thousands of correlated draws. Variational inference (VI) turns inference into optimization: pick a family of simple distributions q, and find the member closest to the posterior. Optimization scales to big data with minibatches ([Hoffman et al. 2013](#references)) and to deep networks with automatic differentiation, which is why VI sits inside variational autoencoders ([9.7](../../09-architectures/07-autoencoders-and-vaes/README.md)), Bayesian neural networks, topic models and probabilistic programming systems (Stan's ADVI, [Kucukelbir et al. 2017](#references); PyMC, Pyro). The price is bias: VI returns the best answer inside the family you chose, and the usual choice is systematically over-confident. Knowing exactly how and why it is wrong is the difference between using VI and trusting it.

## Intuition

You want the posterior p(z | x) over latent variables z, but it is intractable. Choose a family of distributions q(z) you can handle, for example independent Gaussians. Measure how far q is from the posterior with KL(q ‖ p(z | x)) and slide q around until that is as small as possible.

The trouble is that KL(q ‖ p(z | x)) contains the posterior, which you cannot compute. The trick, already used by EM in [7.5](../05-em-and-gaussian-mixtures/README.md), is an identity: the log evidence log p(x) is a constant, and it splits into a computable part (the ELBO) plus the KL you care about. Raising the ELBO lowers the KL by exactly the same amount.

Two pictures to keep:

- **Mean-field** forces q to treat the latent variables as independent. If the true posterior is a tilted ellipse (correlated variables), the best axis-aligned fit sits inside it, too narrow in both directions.
- **Direction.** KL(q ‖ p) punishes q for putting mass where p has none, so q hugs one mode of a bimodal p. KL(p ‖ q) punishes q for missing mass of p, so q stretches over all modes. VI uses the first.

## The idea, precisely

Let x be the observed data, z the latent variables (parameters and hidden variables alike), and p(x, z) the joint, which we can evaluate. For any distribution q(z):

```text
log p(x) = L(q) + KL(q(z) ‖ p(z | x))
L(q)     = E_q[log p(x, z)] − E_q[log q(z)]
         = E_q[log p(x | z)] − KL(q(z) ‖ p(z))
```

The first line follows from p(x) = p(x, z) / p(z | x), taking E_q of the log. L(q) is the **evidence lower bound**. Since KL ≥ 0, L(q) ≤ log p(x), with equality exactly when q = p(z | x). Maximizing L over q minimizes the KL to the posterior, and no normalizing constant is ever needed. The second form of L reads as "reconstruction minus complexity": explain the data well while staying close to the prior. It is the objective of the VAE.

### Mean-field and coordinate ascent (CAVI)

The **mean-field family** is q(z) = Π_j q_j(z_j): independent blocks. Fix all factors but q_j and write E_{-j} for the expectation over the others. Up to constants,

```text
L(q) = E_{q_j}[ E_{-j}[log p(x, z)] ] − E_{q_j}[log q_j(z_j)] + const
     = −KL( q_j ‖ q̃_j ) + const,     log q̃_j(z_j) = E_{-j}[log p(x, z)] − log (normalizer)
```

So L is maximized over q_j by q_j ∝ exp(E_{-j}[log p(x, z)]). **CAVI** (coordinate ascent variational inference) sweeps over j applying this update. Each update cannot decrease L, L is bounded by log p(x), so L converges, to a local optimum in general ([Bishop 2006](#references), section 10.1).

### Worked case: a Normal with unknown mean and precision

Model, with precision τ = 1/σ²:

```text
y_i | μ, τ ~ N(μ, 1/τ)     μ | τ ~ N(μ0, 1/(λ0 τ))     τ ~ Gamma(a0, rate b0)
```

This is conjugate, so the exact posterior is known (a Normal-Gamma): μ | τ, y ~ N(m_n, 1/(λ_n τ)) and τ | y ~ Gamma(a_n, rate b_n), where λ_n = λ0 + n, m_n = (λ0 μ0 + n ȳ)/λ_n, a_n = a0 + n/2 and b_n = b0 + ½ Σ(y_i − ȳ)² + λ0 n (ȳ − μ0)² / (2 λ_n). The coupling between μ and τ (the prior variance of μ is 1/(λ0 τ)) is what mean-field ignores.

Use q(μ, τ) = q(μ) q(τ). The log joint has the terms

```text
log p(y, μ, τ) = (a0 + (n+1)/2 − 1) log τ − τ b0 − (τ/2) [ Σ(y_i − μ)² + λ0 (μ − μ0)² ] + const
```

Taking E over q(τ) and keeping the μ terms gives a quadratic in μ, so q(μ) = N(m, 1/λ) with

```text
m = (λ0 μ0 + n ȳ) / (λ0 + n),      λ = (λ0 + n) E[τ]
```

Taking E over q(μ) and keeping the τ terms gives q(τ) = Gamma(a, rate b) with

```text
a = a0 + (n + 1)/2,      b = b0 + ½ E_q(μ)[ Σ(y_i − μ)² + λ0 (μ − μ0)² ]
  = b0 + ½ [ Σ(y_i − m)² + n/λ + λ0 ((m − μ0)² + 1/λ) ]
```

using E[(y − μ)²] = (y − m)² + 1/λ. E[τ] = a/b feeds back into λ, so iterate until nothing changes.

At the fixed point, λ = (λ0 + n) a / b makes (n + λ0)/λ = b/a, and b0 + ½[Σ(y_i − m)² + λ0 (m − μ0)²] = b_n (the standard completion of squares). So b = b_n + b/(2a), and since a = a_n + ½ this gives **b/a = b_n/a_n: mean-field gets E[τ] exactly right**, and m = m_n. What it gets wrong is the width of μ: 1/λ = b/((λ0 + n) a) = b_n/((λ0 + n) a_n) ignores the extra uncertainty from τ being unknown, whereas the exact marginal variance of μ is b_n / (λ_n (a_n − 1)), which is larger.

The ELBO for this q has a closed form built from E[τ] = a/b, E[log τ] = ψ(a) − log b (ψ is the digamma function), and the entropies of a Normal and a Gamma; it is the function `elbo_normal_gamma` in [`src/vi_scratch.py`](src/vi_scratch.py). Because the model is conjugate we also know log p(y) in closed form, so the gap log p(y) − L(q) is the KL to the exact posterior and can be read off directly.

### Mean-field on a correlated Gaussian

Target p = N(μ, Λ⁻¹) with precision matrix Λ. Then log p = −½ (z − μ)ᵀ Λ (z − μ) + const, and the terms in z_i give the CAVI update q_i = N(m_i, 1/Λ_ii) with

```text
m_i ← μ_i − (1/Λ_ii) Σ_{j≠i} Λ_ij (m_j − μ_j)
```

The fixed point has m = μ (the mean is right) but variance 1/Λ_ii, while the true marginal variance is (Λ⁻¹)_ii ≥ 1/Λ_ii. For two unit-variance coordinates with correlation ρ, the precision matrix is [[1, −ρ], [−ρ, 1]]/(1 − ρ²), so 1/Λ_ii = 1 − ρ² and KL(q ‖ p) = −½ log(1 − ρ²). The stronger the correlation, the narrower the factorized fit relative to truth.

### Which direction of KL

VI minimizes KL(q ‖ p) = E_q[log q − log p]. Wherever p ≈ 0 but q > 0, log(q/p) is large and positive, so q avoids regions the posterior rules out: **mode-seeking** (zero-forcing). The reverse KL(p ‖ q) = E_p[log p − log q] is large wherever p > 0 but q ≈ 0: **mass-covering**. For a Gaussian q, minimizing KL(p ‖ q) matches the mean and covariance of p (moment matching); expectation propagation ([Minka 2001](#references)) builds on that direction. The reverse direction needs samples from p, which VI does not have.

### Gradients when the expectation has no closed form

For non-conjugate models, E_q[log p(x, z)] cannot be computed analytically, so estimate its gradient with samples. Let q_φ have parameters φ.

- **Score-function (REINFORCE) estimator**: ∇_φ E_q[f(z)] = E_q[f(z) ∇_φ log q_φ(z)] ([Williams 1992](#references)). It works for any f, even discrete z or non-differentiable f, but its variance is high.
- **Reparameterization**: write z = g(ε, φ) with ε from a fixed distribution, for example z = m + s ε with ε ~ N(0, 1). Then ∇_φ E_q[f(z)] = E_ε[∇_φ f(g(ε, φ))], an ordinary gradient through a sampled value. Needs f differentiable in z and a reparameterizable q ([Kingma and Welling 2014](#references)).

For q = N(m, diag(s²)) the entropy is Σ log s_i + const, so with w = m + s ⊙ ε:

```text
∂L/∂m       = E_ε[ ∇_w log p(y, w) ]
∂L/∂log s_i = E_ε[ (∇_w log p(y, w))_i ε_i s_i ] + 1
```

In a VAE (9.7), m and s come from an encoder network of x, and the same estimator backpropagates through the sample.

## Build it

All code is in [`src/vi_scratch.py`](src/vi_scratch.py).

### Step 1: the ELBO identity on a model with three states

A latent class z ∈ {0, 1, 2} with prior (0.5, 0.3, 0.2) and likelihoods p(x | z) = (0.1, 0.4, 0.7) for the observed x. Here log p(x) is a three-term sum, so we can check the identity exactly.

```python
import numpy as np

prior = np.array([0.5, 0.3, 0.2])
lik = np.array([0.1, 0.4, 0.7])
joint = prior * lik                               # p(x, z)
log_evidence = np.log(joint.sum())
posterior = joint / joint.sum()

def elbo(q):
    return float(np.sum(q * (np.log(joint) - np.log(q))))

def kl(q, p):
    return float(np.sum(q * np.log(q / p)))

for q in [np.array([1/3, 1/3, 1/3]), np.array([0.2, 0.3, 0.5]), posterior]:
    print(f"ELBO {elbo(q):8.5f}   KL to posterior {kl(q, posterior):.5f}   sum {elbo(q) + kl(q, posterior):.5f}")
print(f"log p(x) = {log_evidence:.5f}")
```

Expected output:

```text
ELBO -1.26209   KL to posterior 0.09091   sum -1.17118
ELBO -1.18863   KL to posterior 0.01745   sum -1.17118
ELBO -1.17118   KL to posterior 0.00000   sum -1.17118
log p(x) = -1.17118
```

Every row sums to log p(x), and the ELBO reaches it only at the posterior.

### Step 2: CAVI on the Normal model against the exact posterior

Thirty observations from N(2, 1.5²), a weak prior (μ0, λ0, a0, b0) = (0, 1, 2, 2).

```python
import numpy as np
from vi_scratch import cavi_normal_gamma, exact_normal_gamma, log_evidence_normal_gamma

rng = np.random.default_rng(0)
y = rng.normal(2.0, 1.5, size=30)
prior = (0.0, 1.0, 2.0, 2.0)                      # mu0, lam0, a0, b0

q, history = cavi_normal_gamma(y, *prior, n_iter=10)
exact = exact_normal_gamma(y, *prior)
log_ev = log_evidence_normal_gamma(y, *prior)

print("ELBO per sweep:", np.round(history[:4], 4), "...")
print(f"final ELBO {history[-1]:.4f}  <=  log p(y) {log_ev:.4f}  (gap = KL to exact posterior = {log_ev - history[-1]:.4f})")
print(f"E[mu]   mean-field {q['m']:.4f}   exact {exact['mn']:.4f}")
print(f"E[tau]  mean-field {q['a'] / q['b']:.4f}   exact {exact['an'] / exact['bn']:.4f}")
exact_var_mu = exact["bn"] / (exact["lamn"] * (exact["an"] - 1))
print(f"Var[mu] mean-field {1 / q['lam']:.5f}   exact {exact_var_mu:.5f}   ratio {1 / q['lam'] / exact_var_mu:.3f}")
```

Expected output:

```text
ELBO per sweep: [-53.5803 -52.4306 -52.4304 -52.4304] ...
final ELBO -52.4304  <=  log p(y) -52.4158  (gap = KL to exact posterior = 0.0146)
E[mu]   mean-field 1.7591   exact 1.7591
E[tau]  mean-field 0.6615   exact 0.6615
Var[mu] mean-field 0.04876   exact 0.05181   ratio 0.941
```

The ELBO increases at every sweep and settles in about three sweeps. The posterior mean of μ and the posterior mean of τ are exact, as derived above; the variance of μ is too small by about 6%.

### Step 3: mean-field on a correlated Gaussian

```python
import numpy as np
from vi_scratch import cavi_gaussian

for rho in [0.0, 0.5, 0.9, 0.99]:
    Sigma = np.array([[1.0, rho], [rho, 1.0]])
    m, v = cavi_gaussian([1.0, -1.0], np.linalg.inv(Sigma), n_iter=500, m_init=[5.0, 5.0])
    kl = abs(-0.5 * np.log(1 - rho**2))
    print(f"rho {rho:4.2f}  mean {np.round(m, 4)}  mean-field variance {v[0]:.4f}  true variance 1.0000  KL(q||p) {kl:.3f}")
```

Expected output:

```text
rho 0.00  mean [ 1. -1.]  mean-field variance 1.0000  true variance 1.0000  KL(q||p) 0.000
rho 0.50  mean [ 1. -1.]  mean-field variance 0.7500  true variance 1.0000  KL(q||p) 0.144
rho 0.90  mean [ 1. -1.]  mean-field variance 0.1900  true variance 1.0000  KL(q||p) 0.830
rho 0.99  mean [ 1.0003 -0.9997]  mean-field variance 0.0199  true variance 1.0000  KL(q||p) 1.959
```

The means are right from a bad start (5, 5), and the variance shrinks to 1 − ρ². At ρ = 0.99 the factorized q reports a standard deviation of 0.14 for a coordinate whose true standard deviation is 1.

### Step 4: the direction of the KL

The target is a two-component mixture p = ½ N(−3, 1) + ½ N(3, 1) and q = N(m, s²). We minimize each KL numerically on a grid and compare with theory: the best forward fit matches the mean (0) and variance (1 + 3² = 10) of p.

```python
import numpy as np
from scipy.optimize import minimize
from vi_scratch import kl_grid, normal_pdf

x = np.linspace(-12, 12, 4801)
dx = x[1] - x[0]
p = 0.5 * normal_pdf(x, -3, 1) + 0.5 * normal_pdf(x, 3, 1)

def reverse(t):                                   # KL(q || p): what VI minimizes
    return kl_grid(normal_pdf(x, t[0], np.exp(t[1])), p, dx)

def forward(t):                                   # KL(p || q): moment matching
    return kl_grid(p, normal_pdf(x, t[0], np.exp(t[1])), dx)

for start in [(-2.0, 0.0), (2.0, 0.0)]:
    r = minimize(reverse, start, method="Nelder-Mead")
    print(f"reverse KL from m={start[0]:+.0f}: m={r.x[0]:+.3f}  s={np.exp(r.x[1]):.3f}  KL={r.fun:.4f}")
f = minimize(forward, (1.0, 0.0), method="Nelder-Mead")
print(f"forward KL:           m={round(f.x[0], 3) + 0.0:.3f}  s={np.exp(f.x[1]):.3f}  KL={f.fun:.4f}   (sqrt(10) = {np.sqrt(10):.3f})")
print(f"log 2 = {np.log(2):.4f}")
```

Expected output:

```text
reverse KL from m=-2: m=-2.984  s=1.023  KL=0.6888
reverse KL from m=+2: m=+2.984  s=1.023  KL=0.6888
forward KL:           m=0.000  s=3.162  KL=0.4620   (sqrt(10) = 3.162)
log 2 = 0.6931
```

The reverse-KL fit locks onto one mode, which one depends on the start, and its KL is just under log 2: it pays for ignoring half of the mass. The forward-KL fit is a wide Gaussian centred between the modes, in a region where p is almost zero.

### Step 5: reparameterization against score function

To estimate d/dm E[w²] for w ~ N(m, s²) (true value 2m), take one sample per estimate and repeat 5,000 times.

```python
import numpy as np
from vi_scratch import reparam_grad_mean, score_function_grad_mean

rng = np.random.default_rng(0)
m, s = 1.0, 0.5
score = [score_function_grad_mean(lambda w: w**2, m, s, 1, rng) for _ in range(5000)]
reparam = [reparam_grad_mean(lambda w: 2 * w, m, s, 1, rng) for _ in range(5000)]
print(f"true value {2 * m}")
print(f"score-function  mean {np.mean(score):.3f}  std {np.std(score):.3f}")
print(f"reparameterized mean {np.mean(reparam):.3f}  std {np.std(reparam):.3f}")
```

Expected output:

```text
true value 2.0
score-function  mean 1.975  std 4.477
reparameterized mean 2.017  std 1.001
```

Both are unbiased. The score-function estimator here equals 2ε + 2ε² + 0.5ε³ for ε ~ N(0, 1), whose exact standard deviation is 4.66, so the sampled 4.48 is noise around it; the reparameterized estimator has exact standard deviation 2s = 1. The reparameterized estimate is several times less noisy because it differentiates f instead of multiplying f by a random score.

### Step 6: fit a factorized Gaussian to a Bayesian linear regression

The exact posterior over weights is Gaussian, so we know the right answer. Two of the three input columns are correlated, which makes mean-field under-dispersed exactly as in Step 3. The optimizer is Adam on the reparameterized ELBO gradient. Adam is gradient ascent (here descent on −ELBO) with a per-parameter step scaled by running averages of the gradient and its square ([8.8](../../08-deep-learning-core/08-optimizers/README.md) covers it).

```python
import numpy as np
from vi_scratch import exact_blr_posterior, fit_meanfield_reparam

rng = np.random.default_rng(0)
X = rng.standard_normal((50, 3))
X[:, 2] = 0.8 * X[:, 1] + 0.6 * X[:, 2]                 # columns 2 and 3 are correlated
y = X @ np.array([1.0, -2.0, 0.5]) + 0.5 * rng.standard_normal(50)
sigma2, alpha = 0.25, 1.0                               # noise variance, prior precision

mean, cov = exact_blr_posterior(X, y, sigma2, alpha)
m, s = fit_meanfield_reparam(X, y, sigma2, alpha, n_steps=4000, lr=0.05, n_samples=100,
                             rng=np.random.default_rng(1))
print("exact posterior mean :", np.round(mean, 4))
print("VI mean              :", np.round(m, 4))
print("exact posterior std  :", np.round(np.sqrt(np.diag(cov)), 4))
print("VI std               :", np.round(s, 4))
print("1/sqrt(Lambda_ii)    :", np.round(1 / np.sqrt(np.diag(np.linalg.inv(cov))), 4))
```

Expected output:

```text
exact posterior mean : [ 1.0889 -2.0505  0.4805]
VI mean              : [ 1.0897 -2.0499  0.4802]
exact posterior std  : [0.0634 0.1318 0.1301]
VI std               : [0.0629 0.0843 0.0834]
1/sqrt(Lambda_ii)    : [0.0628 0.0844 0.0829]
```

The mean is exact up to optimizer noise. The standard deviations match 1/√Λ_ii, the CAVI answer of Step 3, and are smaller than the exact marginal standard deviations, most visibly for the two correlated weights.

## Use it

The same objective in PyTorch, with `torch.distributions.Normal.rsample` for the reparameterized sample and autograd for the gradient, instead of our hand-derived gradients.

```python
import torch

torch.manual_seed(0)
Xt, yt = torch.tensor(X), torch.tensor(y)
mu = torch.zeros(3, dtype=torch.float64, requires_grad=True)
log_s = torch.zeros(3, dtype=torch.float64, requires_grad=True)
opt = torch.optim.Adam([mu, log_s], lr=0.05)
for step in range(2000):
    opt.zero_grad()
    q = torch.distributions.Normal(mu, log_s.exp())
    w = q.rsample((100,))                                      # reparameterized samples, shape (100, 3)
    log_lik = -0.5 * ((yt[None, :] - w @ Xt.T) ** 2).sum(1) / sigma2
    log_prior = -0.5 * alpha * (w**2).sum(1)
    elbo = (log_lik + log_prior).mean() + q.entropy().sum()
    (-elbo).backward()
    opt.step()
print("torch VI mean:", np.round(mu.detach().numpy(), 3))
print("torch VI std :", np.round(log_s.exp().detach().numpy(), 3))
print("max |difference| to exact mean:", float(np.abs(mu.detach().numpy() - mean).max().round(3)))
```

Expected output:

```text
torch VI mean: [ 1.09  -2.052  0.482]
torch VI std : [0.063 0.084 0.083]
max |difference| to exact mean: 0.001
```

The result agrees with the from-scratch fit up to Monte Carlo noise (constant step size, so a little jitter remains; our version decays the step). scikit-learn also uses variational inference inside `BayesianGaussianMixture`, with a Dirichlet prior on the mixture weights that switches off unneeded components:

```python
from sklearn.mixture import BayesianGaussianMixture

rng = np.random.default_rng(0)
blobs = np.vstack([rng.normal(c, 0.5, size=(100, 2)) for c in [(-3, 0), (0, 3), (3, 0)]])
bgm = BayesianGaussianMixture(n_components=8, weight_concentration_prior=0.01, max_iter=500,
                              random_state=0).fit(blobs)
print("weights:", np.round(np.sort(bgm.weights_)[::-1], 3))
```

Expected output:

```text
weights: [0.335 0.332 0.326 0.003 0.003 0.    0.    0.   ]
```

Eight components were offered; three carry nearly all the weight, which matches the three clusters.

## Common mistakes

- **Trusting the variances.** Mean-field posteriors are too narrow whenever latent variables are correlated (Step 3, Step 6). Means are often good, credible intervals are not. Compare with MCMC on a subset when the decision depends on uncertainty.
- **Reading a high ELBO as a good posterior.** The ELBO is a lower bound with an unknown gap. Comparing ELBOs across different q families on the same model is meaningful. Comparing ELBOs across models compares log p(x) only up to two different unknown gaps, so treat it as approximate; and a good ELBO says nothing about the quality of marginals you did not check.
- **Wrong sign or missing entropy term.** With the reparameterization gradient, forgetting the +1 in ∂L/∂log s (the entropy) makes s shrink to zero and q collapse to a point estimate (MAP).
- **Using the score-function estimator when reparameterization applies.** Same expectation, far higher variance (Step 5); training stalls or needs huge batches. Reserve it for discrete latents or non-differentiable f, and add a baseline.
- **Assuming one run is enough.** The ELBO is non-convex for most models; CAVI and SGD reach local optima. Restart from several initializations and compare final ELBOs.

## Summary

- log p(x) = L(q) + KL(q ‖ p(z | x)): maximizing the ELBO L(q) = E_q[log p(x, z)] − E_q[log q] minimizes the KL to the posterior without the normalizing constant.
- Mean-field CAVI updates each factor by q_j ∝ exp(E_{-j}[log p(x, z)]); the ELBO never decreases. On the conjugate Normal model it recovers the exact E[μ] and E[τ] but under-states Var[μ].
- Mean-field on a correlated Gaussian gets the mean right and the variance 1/Λ_ii = 1 − ρ² (unit variances), with KL = −½ log(1 − ρ²).
- KL(q ‖ p) is mode-seeking (it can ignore modes); KL(p ‖ q) is mass-covering and matches moments. VI minimizes the first.
- For non-conjugate models use reparameterization, z = m + s ε, which gives low-variance gradients through samples, or the score-function estimator when z is discrete. This is the engine of the VAE.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hinton, G. E., van Camp, D. (1993). Keeping the neural networks simple by minimizing the description length of the weights. *Proceedings of COLT 1993*, 5–13. https://doi.org/10.1145/168304.168306
- Jordan, M. I., Ghahramani, Z., Jaakkola, T. S., Saul, L. K. (1999). An introduction to variational methods for graphical models. *Machine Learning*, 37(2), 183–233. https://doi.org/10.1023/A:1007665907178
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8, 229–256. https://doi.org/10.1007/BF00992696
- Minka, T. P. (2001). Expectation propagation for approximate Bayesian inference. *Proceedings of UAI 2001*, 362–369. https://arxiv.org/abs/1301.2294
- Hoffman, M. D., Blei, D. M., Wang, C., Paisley, J. (2013). Stochastic variational inference. *Journal of Machine Learning Research*, 14, 1303–1347. https://jmlr.org/papers/v14/hoffman13a.html
- Kingma, D. P., Welling, M. (2014). Auto-encoding variational Bayes. *ICLR 2014*. https://arxiv.org/abs/1312.6114
- Rezende, D. J., Mohamed, S., Wierstra, D. (2014). Stochastic backpropagation and approximate inference in deep generative models. *ICML 2014*, PMLR 32, 1278–1286. https://proceedings.mlr.press/v32/rezende14.html
- Burda, Y., Grosse, R., Salakhutdinov, R. (2016). Importance weighted autoencoders. *ICLR 2016*. https://arxiv.org/abs/1509.00519
- Kucukelbir, A., Tran, D., Ranganath, R., Gelman, A., Blei, D. M. (2017). Automatic differentiation variational inference. *Journal of Machine Learning Research*, 18(14), 1–45. https://jmlr.org/papers/v18/16-107.html
- Blei, D. M., Kucukelbir, A., McAuliffe, J. D. (2017). Variational inference: a review for statisticians. *Journal of the American Statistical Association*, 112(518), 859–877. https://doi.org/10.1080/01621459.2017.1285773
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Chapter 10, sections 10.1-10.2.
- Murphy, K. P. (2023). *Probabilistic Machine Learning: Advanced Topics*. MIT Press. Chapter 10. https://probml.github.io/pml-book/book2.html
