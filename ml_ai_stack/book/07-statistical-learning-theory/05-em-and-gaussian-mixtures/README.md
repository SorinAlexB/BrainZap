# 7.5 EM and Gaussian mixture models

> Track: **Core** · Time: ~75 min · Prerequisites: [3.6 The multivariate Gaussian](../../03-probability-and-statistics/06-multivariate-gaussian/README.md), [3.9 Estimation: MLE and MAP](../../03-probability-and-statistics/09-mle-and-map/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md), [6.14 Clustering](../../06-classical-ml/14-clustering/README.md)
>
> You will be able to: write down a Gaussian mixture model, derive and implement the EM updates for any dimension, prove that each EM iteration cannot decrease the likelihood, match scikit-learn's `GaussianMixture` to machine precision, and pick the number of components with BIC.

**Origin.** Karl Pearson fitted a mixture of two normal distributions to crab measurements by the method of moments in 1894 ([Pearson 1894](#references)). The expectation-maximization algorithm was given its general form, name and convergence proof by [Dempster, Laird and Rubin 1977](#references); its convergence properties were corrected and sharpened by [Wu 1983](#references).

## Why this matters

Real data are often several populations mixed together: heights of men and women, transaction amounts of normal customers and fraudsters, pixel colours of sky and grass. k-means ([6.14](../../06-classical-ml/14-clustering/README.md)) splits such data into groups but gives each point a hard label and assumes round clusters of equal size. A Gaussian mixture gives each point a *probability* of belonging to each group, allows elongated and tilted clusters of different sizes, and is a full density model you can use for anomaly detection (a point with low p(x) is unusual) or for generating new samples.

Fitting it needs EM, and EM is far more general than mixtures. It is the standard way to fit any model with hidden variables: missing data, hidden Markov models ([7.6](../06-hidden-markov-models/README.md)), topic models, factor analysis. Its central identity, the evidence lower bound, is the same one behind variational inference ([7.9](../09-variational-inference/README.md)) and variational autoencoders ([9.7](../../09-architectures/07-autoencoders-and-vaes/README.md)).

## Intuition

Imagine 500 measurements on a line that come from three hidden groups. If you knew which group each point came from, fitting would be trivial: compute each group's mean, variance and share of the points. If you knew the three Gaussians, assigning points would be trivial too: compute, for each point, how likely each group is to have produced it. You know neither.

EM breaks the circle by alternating:

1. **E-step (expectation).** With the current guess of the Gaussians, compute for every point a *responsibility*: the probability that each group produced it. A point midway between two groups might get 0.5 and 0.5.
2. **M-step (maximization).** Refit each Gaussian as if the data were labelled, but weight every point by its responsibility. A point with responsibility 0.5 counts as half a point in each group.

Repeat. Each round the fit gets better (never worse, as we will prove) and it settles at a stable solution. k-means is the limit of EM with equal weights and a shared covariance σ²I as σ → 0, where the responsibilities become 0 or 1.

## The idea, precisely

### The model

A **Gaussian mixture model (GMM)** with K components in D dimensions has mixing weights π₁, ..., π_K (πₖ ≥ 0, Σπₖ = 1), means μₖ ∈ ℝ^D and covariance matrices Σₖ (D × D, symmetric positive definite). Its density is

```text
p(x | theta) = sum_{k=1}^{K} pi_k N(x | mu_k, Sigma_k),        theta = {pi_k, mu_k, Sigma_k}.
```

Equivalently, it is a two-step generative story with a **latent** (hidden) variable z ∈ {1, ..., K}:

```text
z ~ Categorical(pi_1, ..., pi_K),        x | z = k ~ N(mu_k, Sigma_k).
```

Summing the joint p(x, z = k) = πₖ N(x | μₖ, Σₖ) over k gives the mixture density back.

### Why maximum likelihood is hard

For data x₁, ..., x_N the log-likelihood is

```text
log p(X | theta) = sum_{n=1}^{N} log sum_{k=1}^{K} pi_k N(x_n | mu_k, Sigma_k).
```

The sum inside the log prevents the log from simplifying the Gaussians. Set the gradient with respect to μₖ to zero and you get

```text
mu_k = sum_n r_nk x_n / sum_n r_nk,      where   r_nk = pi_k N(x_n | mu_k, Sigma_k) / sum_j pi_j N(x_n | mu_j, Sigma_j).
```

That looks like a weighted average, but the weights r_nk depend on μₖ themselves, so it is an equation, not a solution. There is no closed form. The quantity r_nk is the **responsibility** of component k for point n; by Bayes' rule it is exactly the posterior p(z_n = k | x_n, θ). The same calculation for Σₖ and πₖ gives the other two update formulas below; the next section derives all three ([Deisenroth, Faisal and Ong 2020](#references), section 11.2).

### Deriving the three updates

**A shared first step.** Let p(x) = Σⱼ πⱼ N(x | μⱼ, Σⱼ) and let θₖ stand for μₖ or Σₖ. Only the k-th term of the sum depends on θₖ, and ∂N_k = N_k ∂log N_k, so

```text
∂ log p(x_n) / ∂θₖ = πₖ ∂N_k(x_n) / p(x_n) = [πₖ N_k(x_n) / p(x_n)] ∂ log N_k(x_n) / ∂θₖ = r_nk ∂ log N_k(x_n) / ∂θₖ.
```

The responsibility appears automatically as the weight on each point's gradient of a single-Gaussian log-density.

**The means.** Since ∂/∂μ log N(x | μ, Σ) = Σ⁻¹(x − μ), the stationarity condition is Σ_n r_nk Σₖ⁻¹(x_n − μₖ) = 0. Multiply by Σₖ and solve: μₖ = Σ_n r_nk x_n / N_k, with N_k = Σ_n r_nk.

**The covariances.** Write log N(x | μ, Σ) = −½ log det Σ − ½ (x − μ)ᵀΣ⁻¹(x − μ) + const. Two identities from [2.12](../../02-math-foundations/12-matrix-calculus/README.md) give the derivative with respect to Σ (treating the symmetric matrix's entries as free, which is valid because the result is symmetric): ∂ log det Σ = Σ⁻¹ and ∂ (aᵀΣ⁻¹a) = −Σ⁻¹aaᵀΣ⁻¹. With d_n = x_n − μₖ,

```text
∂ log N_k(x_n) / ∂Σₖ = −½ Σₖ⁻¹ + ½ Σₖ⁻¹ d_n d_nᵀ Σₖ⁻¹.
```

Summing with the weights r_nk and setting to zero gives −½N_kΣₖ⁻¹ + ½Σₖ⁻¹(Σ_n r_nk d_n d_nᵀ)Σₖ⁻¹ = 0. Multiply on the left and right by Σₖ: N_kΣₖ = Σ_n r_nk d_n d_nᵀ, so Σₖ = (1/N_k) Σ_n r_nk (x_n − μₖ)(x_n − μₖ)ᵀ, the weighted sample covariance around the new mean.

**The weights.** The constraint Σₖ πₖ = 1 needs a Lagrange multiplier λ: maximize log p(X) + λ(Σₖ πₖ − 1). Setting the derivative with respect to πₖ to zero,

```text
Σ_n N_k(x_n) / p(x_n) + λ = 0.
```

Multiply by πₖ: Σ_n πₖ N_k(x_n)/p(x_n) = Σ_n r_nk = N_k, so N_k + λπₖ = 0. Sum over k: N + λ = 0, hence λ = −N and πₖ = N_k / N.

All three updates are fixed points of these gradient conditions evaluated at the *current* responsibilities, which is the M-step. They also say that at an EM fixed point (where the responsibilities computed from the parameters reproduce the parameters) the gradient of the log-likelihood is zero: EM converges to a stationary point of the likelihood. Step 7 checks this numerically.

### The EM algorithm for a GMM

Start from any θ with positive definite covariances and repeat until the log-likelihood stops changing:

```text
E-step:   r_nk = pi_k N(x_n | mu_k, Sigma_k) / sum_j pi_j N(x_n | mu_j, Sigma_j)

M-step:   N_k     = sum_n r_nk                                       (effective number of points)
          pi_k    = N_k / N
          mu_k    = (1 / N_k) sum_n r_nk x_n
          Sigma_k = (1 / N_k) sum_n r_nk (x_n - mu_k)(x_n - mu_k)^T  (using the new mu_k)
```

Each M-step formula is the familiar MLE for one Gaussian (sample proportion, mean, covariance), with every point weighted by its responsibility.

### Why it works: the lower bound

Take any distribution q(z) over the latent variable of one point. Multiply and divide by q inside the log-likelihood and use the definition of KL divergence ([3.14](../../03-probability-and-statistics/14-information-theory/README.md)), KL(q ‖ p) = Σ_z q(z) log(q(z)/p(z)) ≥ 0:

```text
log p(x | theta) = sum_z q(z) log p(x | theta)                                  (q sums to 1)
                 = sum_z q(z) log [ p(x, z | theta) / p(z | x, theta) ]          (Bayes)
                 = sum_z q(z) log [ p(x, z | theta) / q(z) ]  +  sum_z q(z) log [ q(z) / p(z | x, theta) ]
                 =            L(q, theta)                      +  KL( q || p(z | x, theta) ).
```

L(q, θ) is called the **evidence lower bound (ELBO)**. Because KL ≥ 0, L(q, θ) ≤ log p(x | θ) for every q, with equality exactly when q is the posterior. Summing over data points gives the same identity for the whole dataset.

EM is coordinate ascent on L:

- **E-step**: set q(z_n) = p(z_n | x_n, θ_old), which are the responsibilities. The KL term becomes 0, so L(q, θ_old) = log p(X | θ_old). The bound touches the log-likelihood.
- **M-step**: choose θ_new to maximize L(q, θ) with q fixed. Only the term Σ_n Σ_k r_nk log p(x_n, z_n = k | θ) depends on θ, the expected complete-data log-likelihood, and with the log of a Gaussian it separates into the closed-form updates above.

**Theorem (monotonicity).** Each EM iteration satisfies log p(X | θ_new) ≥ log p(X | θ_old).

**Proof.** log p(X | θ_new) ≥ L(q, θ_new) ≥ L(q, θ_old) = log p(X | θ_old). The first inequality is the bound (KL ≥ 0), the second holds because θ_new maximizes L(q, ·), and the equality is the E-step. ∎

The log-likelihood is bounded above when every covariance stays away from singular, so the sequence of log-likelihoods converges. It converges to a stationary point under mild conditions ([Wu 1983](#references)), which can be a local maximum or a saddle point, not necessarily the global maximum.

### Three practical problems

1. **Local optima.** Different starting points reach different solutions. Run EM from several initializations and keep the best log-likelihood (`n_init` in scikit-learn).
2. **Degenerate solutions.** Put one component's mean exactly on a data point and shrink its covariance to zero: that point's density goes to infinity, so the likelihood is **unbounded** and the global "maximum" is useless. The fix is to add a small constant to the diagonal of each covariance in the M-step (`reg_covar`, default 10⁻⁶ in scikit-learn), or to use a prior on Σₖ (MAP-EM).
3. **Choosing K.** The likelihood always increases with K. Penalize complexity with the **Bayesian information criterion**: BIC = −2 log p(X | θ̂) + p ln N, where p = (K − 1) + KD + KD(D + 1)/2 counts free parameters. Lower is better. Or choose K by held-out log-likelihood.

The labels of the components are arbitrary: swapping components 1 and 2 gives the same density (*label switching*). Compare fitted mixtures after sorting components, not by index.

## Build it

The from-scratch implementation is in [`src/gmm_em.py`](src/gmm_em.py). We build it in pieces.

### Step 1: a stable Gaussian log-density

Densities of points far from a mean underflow to 0 in floating point, so we work with log-densities throughout. With the Cholesky factor Σ = LLᵀ, the quadratic form is ‖L⁻¹(x − μ)‖² and log det Σ = 2 Σᵢ log Lᵢᵢ ([2.17 Numerical stability](../../02-math-foundations/17-numerical-stability/README.md)).

```python
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal


def log_gaussian(X, mean, cov):
    D = X.shape[1]
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (X - mean).T)
    return -0.5 * (D * np.log(2 * np.pi) + 2 * np.sum(np.log(np.diag(L))) + np.sum(z**2, axis=0))


rng = np.random.default_rng(0)
Xt = rng.normal(size=(5, 2))
cov_t = np.array([[2.0, 0.5], [0.5, 1.0]])
print(np.allclose(log_gaussian(Xt, np.zeros(2), cov_t), multivariate_normal(np.zeros(2), cov_t).logpdf(Xt)))
```

Expected output:

```text
True
```

### Step 2: E-step and M-step

The E-step uses the log-sum-exp trick, log Σₖ e^{aₖ} = m + log Σₖ e^{aₖ − m} with m = maxₖ aₖ, so that responsibilities never divide 0 by 0.

```python
def e_step(X, weights, means, covs):
    log_joint = np.column_stack([np.log(w) + log_gaussian(X, m, c)
                                 for w, m, c in zip(weights, means, covs)])   # log pi_k N(x_n | k)
    log_px = logsumexp(log_joint, axis=1)                                     # log p(x_n)
    return np.exp(log_joint - log_px[:, None]), float(log_px.sum())


def m_step(X, resp, reg_covar=0.0):
    N, D = X.shape
    Nk = resp.sum(axis=0)
    weights = Nk / N
    means = (resp.T @ X) / Nk[:, None]
    covs = np.empty((len(Nk), D, D))
    for k in range(len(Nk)):
        diff = X - means[k]
        covs[k] = (resp[:, k, None] * diff).T @ diff / Nk[k] + reg_covar * np.eye(D)
    return weights, means, covs
```

A quick check of the M-step: with hard 0/1 responsibilities it must reduce to per-group MLEs.

```python
Xc = np.array([[0.0], [2.0], [10.0], [12.0], [14.0]])
hard = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0, 1]], dtype=float)
w, m, c = m_step(Xc, hard)
print("weights", w, " means", m.ravel(), " variances", c.ravel())
```

Expected output:

```text
weights [0.4 0.6]  means [ 1. 12.]  variances [1.         2.66666667]
```

The variances are the MLE (divide by Nₖ, not Nₖ − 1): (1 + 1)/2 = 1 and (4 + 0 + 4)/3 = 8/3.

### Step 3: the EM loop on 1-D data

Three groups with 150, 250 and 100 points. We start from three randomly chosen data points as means, the overall variance for every component, and equal weights, and record the log-likelihood at every iteration.

```python
x1 = np.concatenate([rng.normal(-2, 0.5, 150), rng.normal(1, 1.0, 250), rng.normal(5, 0.7, 100)])
X1 = x1[:, None]


def init_params(X, K, seed):
    r = np.random.default_rng(seed)
    means = X[r.choice(len(X), size=K, replace=False)].copy()
    cov = np.atleast_2d(np.cov(X.T)) + 1e-6 * np.eye(X.shape[1])
    return np.full(K, 1.0 / K), means, np.repeat(cov[None], K, axis=0)


def fit_gmm(X, K, init, max_iter=500, tol=1e-10, reg_covar=0.0):
    weights, means, covs = init
    history = []
    for it in range(1, max_iter + 1):
        resp, ll = e_step(X, weights, means, covs)
        history.append(ll)
        weights, means, covs = m_step(X, resp, reg_covar)
        if len(history) > 1 and abs(history[-1] - history[-2]) / len(X) < tol:
            break
    history.append(e_step(X, weights, means, covs)[1])
    return weights, means, covs, history


weights, means, covs, hist = fit_gmm(X1, 3, init_params(X1, 3, seed=1))
order = np.argsort(means.ravel())
print("iterations:", len(hist) - 1)
print("weights:", np.round(weights[order], 3))
print("means:  ", np.round(means.ravel()[order], 3))
print("stds:   ", np.round(np.sqrt(covs.ravel()[order]), 3))
print("initial means:", np.round(init_params(X1, 3, seed=1)[1].ravel(), 3))
print("log-likelihood at iterations 0, 20, 40, 60, 80, 100:", np.round(np.array(hist)[[0, 20, 40, 60, 80, 100]], 2))
print("final log-likelihood:", round(hist[-1], 4))
print("never decreased:", bool(np.all(np.diff(hist) >= -1e-9)))
```

Expected output:

```text
iterations: 118
weights: [0.293 0.508 0.199]
means:   [-2.019  0.902  5.044]
stds:    [0.486 1.011 0.681]
initial means: [1.768 1.199 0.38 ]
log-likelihood at iterations 0, 20, 40, 60, 80, 100: [-1183.65 -1151.13 -1148.06 -1106.8  -1086.52 -1046.17]
final log-likelihood: -1046.1719
never decreased: True
```

The true values were weights (0.3, 0.5, 0.2), means (−2, 1, 5) and standard deviations (0.5, 1.0, 0.7). The trajectory is worth reading. All three starting means lie near the middle of the data, so for about 40 iterations the components barely separate and the log-likelihood creeps up by only 35. Then they split apart and it climbs by another 100 within 60 iterations. Long plateaus followed by sudden progress are typical of EM, whose convergence is linear and slows down when components overlap.

### Step 4: 2-D data, full covariances, local optima

Four tilted and stretched clusters. We run EM from ten random starts.

```python
from gmm_em import fit_gmm as fit_gmm_src

rng2 = np.random.default_rng(42)
true_means = [[0, 0], [4, 1], [1, 5], [6, 6]]
true_covs = [[[1, 0.6], [0.6, 1]], [[0.6, -0.3], [-0.3, 0.5]], [[1.5, 0], [0, 0.3]], [[0.4, 0], [0, 0.4]]]
X2 = np.vstack([rng2.multivariate_normal(m, c, n) for m, c, n in zip(true_means, true_covs, [200, 150, 150, 100])])

for seed in range(10):
    r = fit_gmm_src(X2, 4, seed=seed, tol=1e-10, reg_covar=1e-6)
    print(f"seed {seed}: log-likelihood {r.history[-1]:9.2f} after {r.n_iter:3d} iterations, monotone: {bool(np.all(np.diff(r.history) >= -1e-8))}")
```

Expected output:

```text
seed 0: log-likelihood  -2160.38 after  28 iterations, monotone: True
seed 1: log-likelihood  -2160.38 after  29 iterations, monotone: True
seed 2: log-likelihood  -2160.38 after  45 iterations, monotone: True
seed 3: log-likelihood  -2264.29 after 456 iterations, monotone: True
seed 4: log-likelihood  -2160.38 after  49 iterations, monotone: True
seed 5: log-likelihood  -2160.38 after  44 iterations, monotone: True
seed 6: log-likelihood  -2160.38 after  55 iterations, monotone: True
seed 7: log-likelihood  -2160.38 after  39 iterations, monotone: True
seed 8: log-likelihood  -2160.38 after  39 iterations, monotone: True
seed 9: log-likelihood  -2160.38 after  34 iterations, monotone: True
```

Nine starts reach the same solution; seed 3 converges slowly to a clearly worse one (lower by about 104). Here two components split the cluster at (0, 0) between them while one wide component covers both clusters at (1, 5) and (6, 6). Every run is monotone, as the theorem promises, and monotone does not mean globally optimal. Keep the best of several starts.

```python
best = max((fit_gmm_src(X2, 4, seed=s, tol=1e-10, reg_covar=1e-6) for s in range(10)), key=lambda r: r.history[-1])
order = np.lexsort((best.means[:, 1], best.means[:, 0]))
print("weights:", np.round(best.weights[order], 3))
print("means:\n", np.round(best.means[order], 2))
print("first covariance:\n", np.round(best.covs[order][0], 2))
```

Expected output:

```text
weights: [0.337 0.245 0.25  0.168]
means:
 [[ 0.02 -0.01]
 [ 0.94  5.03]
 [ 4.01  0.93]
 [ 5.95  6.05]]
first covariance:
 [[1.05 0.67]
 [0.67 0.96]]
```

### Step 5: the likelihood is unbounded

Put one component on a single data point and shrink its variance:

```python
w0 = np.array([0.5, 0.5])
for var in [1e-8, 1e-16, 1e-32, 1e-64, 1e-128, 1e-256]:
    covs0 = np.array([[[x1.var()]], [[var]]])             # component 1: the whole data's spread
    means0 = np.array([[x1.mean()], [x1[0]]])             # component 2 sits on one data point
    print(f"variance {var:>7.0e}: log-likelihood {e_step(X1, w0, means0, covs0)[1]:10.2f}")
```

Expected output:

```text
variance   1e-08: log-likelihood   -1516.81
variance   1e-16: log-likelihood   -1507.60
variance   1e-32: log-likelihood   -1489.18
variance   1e-64: log-likelihood   -1452.34
variance  1e-128: log-likelihood   -1378.65
variance  1e-256: log-likelihood   -1231.29
```

Each time the exponent of the variance doubles, that is, going from σ² to σ⁴, the log-likelihood rises by ½ ln(1/σ²): 9.2 from 1e-8 to 1e-16 and 18.4 from 1e-16 to 1e-32 in the table above. the spike's term log(0.5 · N(x | x, σ²)) = log 0.5 − ½ log(2πσ²) grows without limit while nothing else changes. In exact arithmetic this absurd two-component "fit" overtakes the good three-component fit of Step 3 once σ² drops below about 10⁻⁴¹⁷, smaller than a float64 can even hold, and with more spikes on more points the likelihood can be made as large as you like. EM can drift towards such a spike when a component captures very few points; `reg_covar` puts a floor under every variance.

### Step 6: choosing K with BIC

```python
from gmm_em import bic

print(" K    BIC")
for K in range(1, 7):
    r = max((fit_gmm_src(X2, K, seed=s, tol=1e-8, reg_covar=1e-6) for s in range(5)), key=lambda r: r.history[-1])
    print(f"{K:>2} {bic(X2, r):8.1f}")
```

Expected output:

```text
 K    BIC
 1   5568.8
 2   4941.1
 3   4647.2
 4   4467.9
 5   4495.4
 6   4515.1
```

BIC is lowest at K = 4, the true number of clusters. Beyond it the likelihood still improves slightly, but not by enough to pay for 6 extra parameters per component.

### Step 7: the gradients vanish at the EM fixed point

Use the closed-form gradients of the derivation (`grad_means`, `grad_covs`, `grad_weight_logits` with π = softmax of unconstrained logits) on the four-cluster data. First check them against finite differences at a starting point, then evaluate them at the converged EM solution.

```python
from gmm_em import grad_covs, grad_means, grad_weight_logits, init_params, log_likelihood

w0, m0, c0 = init_params(X2, 4, 0)
rs = np.random.default_rng(0)
G = grad_covs(X2, w0, m0, c0)
eps = 1e-6
for k in range(2):
    S = rs.normal(size=(2, 2)); S = S + S.T                       # a symmetric direction
    cp, cm = c0.copy(), c0.copy()
    cp[k] += eps * S; cm[k] -= eps * S
    num = (log_likelihood(X2, w0, m0, cp) - log_likelihood(X2, w0, m0, cm)) / (2 * eps)
    print(f"component {k}: finite-difference directional derivative = {num:9.4f}, closed form <G, S> = {np.sum(G[k] * S):9.4f}")
a = np.log(w0)
softmax = lambda v: np.exp(v) / np.exp(v).sum()
ga = grad_weight_logits(X2, w0, m0, c0)
num_a = [(log_likelihood(X2, softmax(a + eps * np.eye(4)[k]), m0, c0) - log_likelihood(X2, softmax(a - eps * np.eye(4)[k]), m0, c0)) / (2 * eps) for k in range(4)]
print("weight-logit gradient: closed form", np.round(ga, 3), " finite differences", np.round(num_a, 3))

fit = fit_gmm_src(X2, 4, seed=0, tol=1e-13, max_iter=20000)
g_mu = np.abs(grad_means(X2, fit.weights, fit.means, fit.covs)).max()
g_cov = np.abs(grad_covs(X2, fit.weights, fit.means, fit.covs)).max()
g_w = np.abs(grad_weight_logits(X2, fit.weights, fit.means, fit.covs)).max()
print("largest gradient at the starting point:", round(float(np.abs(grad_means(X2, w0, m0, c0)).max()), 1), round(float(np.abs(G).max()), 1), round(float(np.abs(ga).max()), 1))
print("gradients at the EM solution are all below 1e-3:", bool(max(g_mu, g_cov, g_w) < 1e-3))
```

Expected output:

```text
component 0: finite-difference directional derivative =    1.8578, closed form <G, S> =    1.8578
component 1: finite-difference directional derivative =  -13.7160, closed form <G, S> =  -13.7160
weight-logit gradient: closed form [ 23.338 -30.771 -16.294  23.727]  finite differences [ 23.338 -30.771 -16.294  23.727]
largest gradient at the starting point: 39.1 8.4 30.8
gradients at the EM solution are all below 1e-3: True
```

The closed-form gradients agree with finite differences, and at the converged parameters the gradient with respect to the means, the covariances and the weight logits is zero to numerical precision. Since the three conditions are exactly what the M-step solves, a fixed point of EM is a stationary point of the log-likelihood.

### Step 8: covariance types and their parameter counts

A full covariance matrix per component is the most flexible choice and the most expensive: D(D + 1)/2 numbers per component. Scikit-learn offers three cheaper ones, each a different assumption about the shape of a cluster:

| `covariance_type` | Shape of each component | Covariance parameters | For K = 4, D = 2 | For K = 4, D = 20 |
| --- | --- | --- | --- | --- |
| `full` | any ellipse, any orientation | K·D(D + 1)/2 | 12 | 840 |
| `tied` | the same ellipse for every component | D(D + 1)/2 | 3 | 210 |
| `diag` | axis-aligned ellipse, own widths | K·D | 8 | 80 |
| `spherical` | a circle, own radius | K | 4 | 4 |

On top of the covariances every model has K − 1 free weights and K·D means. Fewer parameters mean less overfitting and a faster fit, but a wrong shape assumption costs likelihood, and BIC (Step 6) weighs the two. We fit all four to the 2-D data of Step 4, which has tilted ellipses of different sizes, so the full model should win:

```python
from sklearn.mixture import GaussianMixture
from gmm_em import n_parameters

print(f"{'type':10s} {'params':>6s}  {'sklearn':>7s}  {'log-lik':>9s}  {'BIC':>8s}")
for ctype in ("full", "tied", "diag", "spherical"):
    g = GaussianMixture(4, covariance_type=ctype, n_init=3, random_state=0).fit(X2)
    ours = n_parameters(4, 2, ctype)
    print(f"{ctype:10s} {ours:6d}  {g._n_parameters():7d}  {g.score(X2) * len(X2):9.1f}  {g.bic(X2):8.1f}")
```

Expected output:

```text
type       params  sklearn    log-lik       BIC
full           23       23    -2160.5    4468.2
tied           14       14    -2282.0    4653.5
diag           19       19    -2246.0    4613.6
spherical      15       15    -2279.7    4655.3
```

Our count equals scikit-learn's (its method name starts with an underscore, so it is internal; the formula is what matters). The full model has the best likelihood and the lowest BIC even after paying 4 more parameters than `diag`: the clusters really are tilted, and a diagonal or circular model cannot represent that. `tied` and `spherical` are the worst: the four clusters differ in size and shape, which one shared ellipse or one radius per circle cannot capture. If your clusters were circles of similar size, `spherical` or `tied` would win on BIC and train faster. With D = 20 and many components, the full model's parameter count can rival the number of data points, and the diagonal or tied variants become the sensible default.

### Step 9: anomaly detection with a mixture density

A fitted mixture is a density model, so it can say how typical a point is. **Anomaly detection by density threshold**: compute the log-density of each point with `score_samples`, and flag the points whose density is below a threshold. A convenient way to set the threshold is a percentile of the *training* scores: with the 2nd percentile, 2% of the training points are flagged by construction, and you expect the true anomalies to fall below it because they lie where the model has little mass. We create 800 normal training points from the four clusters (Step 4), test on 1,000 normal and 100 anomalous points (anomalies uniform over a wide box), and move the percentile:

```python
from gmm_em import make_gmm_anomaly_data

X_train, _ = make_gmm_anomaly_data(800, 0, seed=0)
X_test, is_odd = make_gmm_anomaly_data(1000, 100, seed=1)
gmm = GaussianMixture(4, n_init=5, random_state=0).fit(X_train)
train_scores, test_scores = gmm.score_samples(X_train), gmm.score_samples(X_test)

print("percentile  threshold  train flagged  precision  recall")
for q in (1, 2, 5, 10, 20):
    thr = np.percentile(train_scores, q)
    flagged = test_scores < thr
    precision = (flagged & is_odd).sum() / max(flagged.sum(), 1)
    recall = (flagged & is_odd).sum() / is_odd.sum()
    print(f"{q:9d}%  {thr:9.2f}  {np.mean(train_scores < thr):12.1%}  {precision:9.3f}  {recall:6.3f}")
```

Expected output:

```text
percentile  threshold  train flagged  precision  recall
        1%      -6.84          1.0%      0.777   0.730
        2%      -6.24          2.0%      0.699   0.790
        5%      -5.59          5.0%      0.582   0.820
       10%      -4.81         10.0%      0.411   0.850
       20%      -4.23         20.0%      0.298   0.910
```

The flagged fraction of the training set equals the percentile, as designed. Moving the percentile trades precision against recall. A low percentile flags only very unlikely points (precision 0.78 at 1%) and misses anomalies that land near a cluster; a high one catches more of them (recall 0.91 at 20%) but flags a lot of normal data (precision 0.30). Some uniformly scattered anomalies fall inside a normal cluster by chance, so no threshold gets full recall without flagging real data. Choose the percentile from the cost of a false alarm against a missed anomaly, as in [6.6](../../06-classical-ml/06-evaluation-metrics/README.md).

The method assumes the training data are mostly normal. When anomalies are present in training, the mixture tries to explain them too:

```python
X_dirty, _ = make_gmm_anomaly_data(800, 160, seed=0)             # 20% of the training rows are anomalies
for name, Xtr in (("clean training", X_train), ("20% contaminated", X_dirty)):
    g = GaussianMixture(4, n_init=5, random_state=0).fit(Xtr)
    thr = np.percentile(g.score_samples(Xtr), 2)
    flagged = g.score_samples(X_test) < thr
    print(f"{name:17s} largest component volume (det of covariance) {np.linalg.det(g.covariances_).max():5.2f}, "
          f"threshold {thr:6.2f}, precision {(flagged & is_odd).sum() / flagged.sum():.3f}, recall {(flagged & is_odd).sum() / is_odd.sum():.3f}")
```

Expected output:

```text
clean training    largest component volume (det of covariance)  0.62, threshold  -6.24, precision 0.699, recall 0.790
20% contaminated  largest component volume (det of covariance)  3.80, threshold -10.11, precision 1.000, recall 0.150
```

With contamination the components stretch to cover the stray points, so the typical density falls, the threshold drops to a very small value, and recall collapses (the same 2% rule now flags only the most extreme points, which are not necessarily the anomalies). Remedies: clean the training data with a first pass (fit, drop the lowest-density rows, refit), use a robust method, or set the threshold from a labelled validation set instead of a percentile.

## Use it

scikit-learn's `GaussianMixture` implements the same algorithm: the same E-step, the same M-step with `reg_covar` added to the diagonal, and the same stopping rule (change in mean log-likelihood per point below `tol`). Given identical starting parameters the two implementations should agree to round-off. `precisions_init` takes inverse covariances, and `score(X)` returns the *mean* log-likelihood per point.

```python
import warnings
from sklearn.mixture import GaussianMixture

for name, X, K, seed in [("1-D", X1, 3, 1), ("2-D", X2, 4, 0)]:
    init = init_params(X, K, seed)
    mine = fit_gmm_src(X, K, init=init, tol=1e-10, reg_covar=1e-6)
    sk = GaussianMixture(K, covariance_type="full", tol=1e-10, reg_covar=1e-6, max_iter=500,
                         weights_init=init[0], means_init=init[1],
                         precisions_init=np.linalg.inv(init[2])).fit(X)
    print(f"{name}: iterations {mine.n_iter} vs {sk.n_iter_}, "
          f"means match {np.allclose(mine.means, sk.means_, atol=1e-8)}, "
          f"covariances match {np.allclose(mine.covs, sk.covariances_, atol=1e-8)}, "
          f"log-lik {mine.history[-1]:.4f} vs {sk.score(X) * len(X):.4f}, "
          f"BIC {bic(X, mine):.2f} vs {sk.bic(X):.2f}")
```

Expected output:

```text
1-D: iterations 118 vs 118, means match True, covariances match True, log-lik -1046.1719 vs -1046.1719, BIC 2142.06 vs 2142.06
2-D: iterations 28 vs 28, means match True, covariances match True, log-lik -2160.3801 vs -2160.3801, BIC 4467.89 vs 4467.89
```

The same iteration count, the same parameters and the same log-likelihood and BIC. In everyday use you would let scikit-learn initialize with k-means and restart several times: `GaussianMixture(n_components=4, n_init=5, random_state=0).fit(X)`. It also offers `covariance_type="diag"`, `"spherical"` and `"tied"`, which cut parameters when D is large, and `BayesianGaussianMixture`, which puts priors on the parameters and can switch off unneeded components.

## Common mistakes

- **Computing densities instead of log-densities.** In 50 dimensions a point that is far, in Mahalanobis distance, from every component easily gets a density below 10⁻³⁰⁰ under all of them, so responsibilities become 0/0. Always use log-densities and log-sum-exp.
- **Trusting a single run.** EM is monotone, not global. One unlucky start (seed 3 above) can stall at a much worse solution. Use several starts or a k-means initialization.
- **Letting a covariance collapse.** A component that captures one or two points shrinks towards a spike and the log-likelihood shoots up. Add `reg_covar`, use fewer components, or use a prior.
- **Comparing components by index.** Component 0 in one run may be component 2 in another. Sort by mean or match components before comparing.
- **Picking K by training log-likelihood.** It never decreases with K. Use BIC, AIC or held-out likelihood.

## Summary

- A GMM is p(x) = Σₖ πₖ N(x | μₖ, Σₖ), or equivalently a latent class z ~ Cat(π) followed by x | z ~ N(μ_z, Σ_z).
- The responsibilities r_nk = p(z_n = k | x_n) are a Bayes' rule posterior; the M-step is weighted MLE: πₖ = Nₖ/N, μₖ = weighted mean, Σₖ = weighted covariance.
- log p(x | θ) = ELBO(q, θ) + KL(q ‖ p(z | x, θ)). EM alternates q ← posterior (E) and θ ← argmax ELBO (M), so the log-likelihood never decreases.
- EM converges to a stationary point, often local. Restart, regularize covariances (the likelihood is unbounded), and choose K with BIC.
- Our implementation matches scikit-learn's `GaussianMixture` parameter for parameter when started from the same point.
- Covariance types trade flexibility for parameters: full K·D(D+1)/2, tied D(D+1)/2, diag K·D, spherical K (plus K−1 weights and K·D means); compare them by BIC.
- A GMM is a density model: flag points whose `score_samples` is below a percentile of the training scores. The percentile sets the false-alarm rate on training data and moves the precision/recall trade-off, and contamination of the training data stretches the components and weakens the detector.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Pearson, K. (1894). Contributions to the mathematical theory of evolution. *Philosophical Transactions of the Royal Society A*, 185, 71–110. https://doi.org/10.1098/rsta.1894.0003
- Dempster, A. P., Laird, N. M., Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society, Series B*, 39(1), 1–38. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x
- Wu, C. F. J. (1983). On the convergence properties of the EM algorithm. *The Annals of Statistics*, 11(1), 95–103. https://doi.org/10.1214/aos/1176346060
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Chapter 11 (density estimation with Gaussian mixture models). https://mml-book.com
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Chapter 9.
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics*, 6(2), 461–464. https://doi.org/10.1214/aos/1176344136
- scikit-learn developers. Gaussian mixture models. https://scikit-learn.org/stable/modules/mixture.html
- Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. (mixture module; covariance types)
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 8, "Unsupervised Learning Techniques" (Gaussian mixtures: covariance types, anomaly detection).
