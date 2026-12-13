# 7.8 Markov chain Monte Carlo

> Track: **Deep** · Time: ~90 min · Prerequisites: [3.13 Bayesian inference](../../03-probability-and-statistics/13-bayesian-inference/README.md), [3.7 Law of large numbers and the central limit theorem](../../03-probability-and-statistics/07-lln-and-clt/README.md), [3.6 The multivariate Gaussian](../../03-probability-and-statistics/06-multivariate-gaussian/README.md), [7.4 Probabilistic graphical models](../04-probabilistic-graphical-models/README.md)
>
> You will be able to: prove that Metropolis-Hastings leaves the target distribution invariant, implement random-walk Metropolis and Gibbs samplers, check them against posteriors known in closed form, tune the step size, and diagnose a chain with autocorrelation, effective sample size and split R-hat.

**Origin.** The Metropolis algorithm was published by Nicholas Metropolis, Arianna and Marshall Rosenbluth and Augusta and Edward Teller in 1953 to compute properties of a system of interacting particles at Los Alamos ([Metropolis et al. 1953](#references)). W. K. Hastings generalized it to asymmetric proposals and presented it to statisticians in 1970 ([Hastings 1970](#references)). Stuart and Donald Geman introduced the Gibbs sampler for image restoration in 1984 ([Geman and Geman 1984](#references)), and [Gelfand and Smith 1990](#references) showed its power for Bayesian computation, which started the widespread use of MCMC in statistics.

## Why this matters

Bayesian inference ([3.13](../../03-probability-and-statistics/13-bayesian-inference/README.md)) gives you a posterior p(θ | D) ∝ p(D | θ) p(θ), but only up to the constant p(D) = ∫ p(D | θ) p(θ) dθ. With one or two parameters you can put θ on a grid. With ten parameters a grid of 100 points per axis has 10²⁰ cells; with the thousands of parameters of a hierarchical model or a Bayesian neural network, no grid exists. Exact inference in graphical models is NP-hard in general ([7.4](../04-probabilistic-graphical-models/README.md)). MCMC sidesteps all of this: it draws (correlated) samples from the posterior while only ever evaluating the *unnormalized* density, and every posterior summary becomes an average over samples. It is what Stan and PyMC run by default. Its failure mode is silent: a chain that has not mixed still prints numbers, which is why the diagnostics in this chapter are not optional.

## Intuition

Picture the posterior as a landscape whose height at θ is the unnormalized density p̃(θ) = p(D | θ) p(θ). You walk on it. At each step you propose a small random move. If the new spot is higher, you go. If it is lower, you go only with probability p̃(new)/p̃(current), so a spot half as high is accepted half the time; otherwise you stay put and record the current spot again.

Uphill moves are always taken and downhill moves sometimes, so the walker spends most of its time on high ground but still visits the slopes. The rule is tuned so that, in the long run, the fraction of time spent in any region equals that region's posterior probability. Only the *ratio* of heights is used, so the unknown constant p(D) cancels. That single fact is why MCMC works for posteriors you cannot normalize.

The price is correlation. Consecutive positions are close to each other, so 10,000 steps carry less information than 10,000 independent draws. How much less is measured by the effective sample size.

## The idea, precisely

### Markov chains and their stationary distribution

A **Markov chain** is a sequence x₀, x₁, x₂, ... in which x_{t+1} is drawn from a **transition kernel** T(x' | x) that depends only on the current state. A distribution π is **stationary** (invariant) for T if drawing x ~ π and then x' ~ T(· | x) gives x' ~ π again:

```text
π(x') = Σ_x π(x) T(x' | x)          (an integral for continuous states)
```

On a finite state space with transition matrix P (rows sum to 1), this says πP = π: π is a left eigenvector of P with eigenvalue 1.

A sufficient and easy-to-check condition is **detailed balance** (reversibility):

```text
π(x) T(x' | x) = π(x') T(x | x')     for all x, x'.
```

Sum both sides over x: the left is Σ_x π(x)T(x' | x), the right is π(x') Σ_x T(x | x') = π(x'). So detailed balance implies stationarity. In words: in equilibrium the flow of probability from x to x' equals the flow back.

Stationarity alone is not enough; the chain must also be able to reach every region (**irreducible**) and must not cycle deterministically (**aperiodic**). For such chains on a finite space, the distribution of x_t converges to π from any start, and the **ergodic average** (1/N) Σ_t h(x_t) converges to E_π[h(x)]. The continuous-state versions need extra technical conditions, all satisfied by the samplers here ([Robert and Casella 2004](#references), chapter 6).

### Metropolis-Hastings

Goal: sample from π(x) = p̃(x)/Z, knowing only p̃. Pick a **proposal** distribution q(x' | x) that is easy to sample. From the current x:

```text
1. draw x' ~ q(· | x)
2. compute the acceptance probability  a(x, x') = min( 1,  p̃(x') q(x | x') / ( p̃(x) q(x' | x) ) )
3. with probability a move to x'; otherwise stay at x (and record x again)
```

Z cancels in the ratio. For a symmetric proposal, q(x' | x) = q(x | x'), such as the random walk x' = x + s·ε with ε ~ N(0, I), the q terms cancel and a = min(1, p̃(x')/p̃(x)): the original Metropolis algorithm. The factor q(x | x')/q(x' | x) is the Hastings correction for proposals that prefer some directions.

**Theorem.** The Metropolis-Hastings kernel satisfies detailed balance with respect to π, so π is stationary.

**Proof.** For x' ≠ x the chain moves from x to x' only by proposing x' and accepting it, so T(x' | x) = q(x' | x) a(x, x'). Then

```text
π(x) T(x' | x) = π(x) q(x' | x) · min(1, π(x') q(x | x') / (π(x) q(x' | x)))
               = min( π(x) q(x' | x),  π(x') q(x | x') ),
```

which is symmetric in x and x', so it also equals π(x') T(x | x'). For x' = x detailed balance holds trivially. ∎

Rejections are essential: the repeated value is how the chain spends the right amount of time in high-density regions. Dropping repeated values biases the answer.

### Gibbs sampling

For x = (x₁, ..., x_d), a **Gibbs sampler** updates one coordinate at a time by drawing it from its **full conditional** given all the others, p(x_j | x_{−j}). It needs no tuning, but it needs full conditionals you can sample, which is common in conjugate models and in graphical models, where p(x_j | x_{−j}) depends only on x_j's Markov blanket ([7.4](../04-probabilistic-graphical-models/README.md)).

Gibbs is Metropolis-Hastings with acceptance probability 1. Propose x' = (x'_j, x_{−j}) with q(x' | x) = p(x'_j | x_{−j}). Writing π(x) = p(x_j | x_{−j}) p(x_{−j}),

```text
π(x') q(x | x')     p(x'_j | x_{−j}) p(x_{−j}) · p(x_j | x_{−j})
---------------  =  -------------------------------------------  =  1.
π(x) q(x' | x)      p(x_j | x_{−j}) p(x_{−j}) · p(x'_j | x_{−j})
```

Each coordinate update therefore leaves π invariant, and so does a sweep through all coordinates.

### How good are the samples?

For a stationary chain with variance σ² = Var_π[h] and lag-t autocorrelation ρ_t = Corr(h(x_s), h(x_{s+t})), a Markov chain central limit theorem gives, for large N,

```text
Var[ (1/N) Σ_t h(x_t) ]  ≈  σ² τ / N,        τ = 1 + 2 Σ_{t≥1} ρ_t
```

τ is the **integrated autocorrelation time**, and **ESS** = N/τ is the **effective sample size**: the number of independent draws that would give the same precision. The **Monte Carlo standard error** of a posterior mean is σ/√ESS. Estimated autocorrelations at large lags are pure noise, so the sum must be truncated. We use Geyer's **initial positive sequence**: sum the pairs ρ_{2k} + ρ_{2k+1} while they stay positive ([Geyer 1992](#references)). A check you can do by hand: for an AR(1) process x_{t+1} = φx_t + noise, ρ_t = φᵗ and τ = 1 + 2φ/(1 − φ) = (1 + φ)/(1 − φ).

**Split R-hat** compares several chains started from dispersed points ([Gelman and Rubin 1992](#references); split version in [Gelman et al. 2013](#references), section 11.4). Split each of the chains in half, giving m half-chains of length n. With W the mean within-chain variance and B/n the variance of the chain means,

```text
var⁺ = ((n − 1)/n) W + B/n,        R̂ = sqrt( var⁺ / W )
```

If all half-chains explore the same distribution, B/n is small and R̂ ≈ 1. If they disagree (stuck in different modes, or still drifting from their starts), R̂ > 1. A common rule is to require R̂ < 1.01 and a bulk ESS of at least 400 for every quantity you report ([Vehtari et al. 2021](#references), who also recommend a rank-normalized R̂ that is more robust to heavy tails). Discard an initial **warm-up** (burn-in) portion of each chain, while it travels from its starting point to the high-density region.

### Tuning the random walk

The step size s controls a trade-off. Tiny steps are almost always accepted but the chain crawls. Huge steps leap into low-density regions and are almost always rejected, so the chain sits still. For random-walk Metropolis on a d-dimensional target made of independent identical components, the optimal acceptance rate tends to 0.234 as d → ∞ ([Roberts, Gelman and Gilks 1997](#references)); in one dimension the best rate is about 0.44 ([Roberts and Rosenthal 2001](#references)). These are guides, not laws. Random walks also scale badly with dimension and with correlation between parameters; Hamiltonian Monte Carlo ([Duane et al. 1987](#references); [Neal 2011](#references)) uses gradients of log p̃ to propose distant moves that are still accepted, and its adaptive variant NUTS ([Hoffman and Gelman 2014](#references)) is the default sampler in Stan and PyMC. Exercise 5 builds a basic HMC.

## Build it

The samplers and diagnostics live in [`src/mcmc_samplers.py`](src/mcmc_samplers.py).

### Step 1: an exact check on four states

Target π ∝ (1, 2, 3, 4) on states 0..3 arranged in a ring. The proposal moves to one of the two neighbours with probability ½ each (symmetric). We build the exact Metropolis-Hastings transition matrix and check the theory with linear algebra, no randomness needed.

```python
import numpy as np
from mcmc_samplers import mh_transition_matrix

target = np.array([1.0, 2.0, 3.0, 4.0])          # unnormalized
Q = np.zeros((4, 4))
for i in range(4):
    Q[i, (i + 1) % 4] = Q[i, (i - 1) % 4] = 0.5
P = mh_transition_matrix(target, Q)
pi = target / target.sum()
print("transition matrix P:\n", np.round(P, 4))
print("pi P =", pi @ P)
print("detailed balance pi_i P_ij = pi_j P_ji:", np.allclose(pi[:, None] * P, (pi[:, None] * P).T))
print("distribution after 50 steps from state 0:", np.round(np.linalg.matrix_power(P, 50)[0], 4))
```

Expected output:

```text
transition matrix P:
 [[0.     0.5    0.     0.5   ]
 [0.25   0.25   0.5    0.    ]
 [0.     0.3333 0.1667 0.5   ]
 [0.125  0.     0.375  0.5   ]]
pi P = [0.1 0.2 0.3 0.4]
detailed balance pi_i P_ij = pi_j P_ji: True
distribution after 50 steps from state 0: [0.1 0.2 0.3 0.4]
```

Read row 1 (state 1, weight 2): a proposal to state 2 (weight 3) is uphill and always accepted, 0.5; a proposal to state 0 (weight 1) is accepted with probability 1/2, giving 0.25; the rejected 0.25 stays on the diagonal. Row 0 has no self-loop because both neighbours are uphill. Even so, the chain is aperiodic because other states have self-loops, and starting from state 0 it forgets where it began: after 50 steps the distribution is π to four decimals.

Now simulate it and count visits:

```python
rng = np.random.default_rng(0)
cum = np.cumsum(P, axis=1)
state, visits = 0, np.zeros(4)
for u in rng.uniform(size=100_000):
    state = int(np.searchsorted(cum[state], u, side="right"))
    visits[state] += 1
print("visit frequencies:", visits / visits.sum())
```

Expected output:

```text
visit frequencies: [0.10122 0.20117 0.29886 0.39875]
```

### Step 2: random-walk Metropolis on a posterior we know

7 conversions in 20 trials with a Beta(2, 2) prior. Chapter 3.13 tells us the exact posterior is Beta(2 + 7, 2 + 13) = Beta(9, 15). We pretend not to know it and give the sampler only the unnormalized log-density log p̃(p) = 8 log p + 14 log(1 − p), with −∞ outside (0, 1) so that proposals outside the support are always rejected.

```python
from scipy import stats
from mcmc_samplers import effective_sample_size, rw_metropolis


def log_post_p(x):
    p = x[0]
    if not 0.0 < p < 1.0:
        return -np.inf
    return 8 * np.log(p) + 14 * np.log1p(-p)


chain, acc = rw_metropolis(log_post_p, [0.99], 20_000, step=0.15, rng=np.random.default_rng(1))
print("first 6 values:", np.round(chain[:6, 0], 3))
draws = chain[1000:, 0]                                    # discard 1,000 warm-up steps
exact = stats.beta(9, 15)
print(f"acceptance rate {acc:.3f}, ESS {effective_sample_size(draws):.0f} of {draws.size}")
print(f"mean  MCMC {draws.mean():.4f}   exact {exact.mean():.4f}")
print(f"std   MCMC {draws.std():.4f}   exact {exact.std():.4f}")
print("2.5%, 50%, 97.5% quantiles MCMC ", np.round(np.quantile(draws, [0.025, 0.5, 0.975]), 4))
print("2.5%, 50%, 97.5% quantiles exact", np.round(exact.ppf([0.025, 0.5, 0.975]), 4))
mcse = draws.std() / np.sqrt(effective_sample_size(draws))
print(f"Monte Carlo standard error of the mean: {mcse:.4f}; error vs exact: {abs(draws.mean() - exact.mean()):.4f}")
```

Expected output:

```text
first 6 values: [0.99  0.99  0.99  0.909 0.909 0.909]
acceptance rate 0.586, ESS 3638 of 19000
mean  MCMC 0.3731   exact 0.3750
std   MCMC 0.0952   exact 0.0968
2.5%, 50%, 97.5% quantiles MCMC  [0.1982 0.3695 0.5648]
2.5%, 50%, 97.5% quantiles exact [0.1971 0.3715 0.5727]
Monte Carlo standard error of the mean: 0.0016; error vs exact: 0.0019
```

We started at the deliberately bad value 0.99. The first values show rejections (repeats) and the walk towards the bulk of the posterior near 0.37; the warm-up discards that transient. After it, the sampler reproduces the exact mean, standard deviation and quantiles, and the actual error of the mean (0.0019) is about one Monte Carlo standard error (0.0016), as it should be. The 19,000 correlated draws are worth about 3,600 independent ones.

### Step 3: tuning the step size

```python
print(" step  acceptance    ESS    mean")
for step in [0.01, 0.05, 0.15, 0.5, 2.0]:
    ch, acc = rw_metropolis(log_post_p, [0.5], 20_000, step, np.random.default_rng(2))
    d = ch[1000:, 0]
    print(f"{step:5.2f}  {acc:10.3f} {effective_sample_size(d):6.0f}  {d.mean():.4f}")
```

Expected output:

```text
 step  acceptance    ESS    mean
 0.01       0.968     69  0.3800
 0.05       0.842    769  0.3773
 0.15       0.587   3676  0.3774
 0.50       0.238   2877  0.3757
 2.00       0.063    460  0.3777
```

The posterior standard deviation is about 0.1. Steps much smaller (0.01) are accepted 97% of the time yet give only 69 effective draws: the chain diffuses slowly. Steps much larger (2.0) are rejected 94% of the time. The best ESS in the table is at acceptance 0.59 (step 0.15), between the two extremes, which is consistent with the one-dimensional guideline of about 0.44 (the table has no run near 0.44 itself). A high acceptance rate is not a sign of a good sampler.

### Step 4: Gibbs on a correlated Gaussian

For (x₁, x₂) ~ N(0, [[1, ρ], [ρ, 1]]), the full conditionals from [3.6](../../03-probability-and-statistics/06-multivariate-gaussian/README.md) are x₁ | x₂ ~ N(ρx₂, 1 − ρ²) and x₂ | x₁ ~ N(ρx₁, 1 − ρ²). Substituting one into the other, the sequence of x₁ values is an AR(1) process with coefficient ρ², so its lag-1 autocorrelation is ρ² and its ESS is N(1 − ρ²)/(1 + ρ²).

```python
from mcmc_samplers import autocorrelation, gibbs_bivariate_normal

print(" rho  lag-1 autocorr  (theory)    ESS  (theory)   corr(x1, x2)")
for rho in [0.5, 0.9, 0.99]:
    g = gibbs_bivariate_normal(rho, 20_000, np.random.default_rng(3))
    print(f"{rho:4.2f} {autocorrelation(g[:, 0], 1)[1]:15.3f} {rho**2:9.3f} {effective_sample_size(g[:, 0]):7.0f} "
          f"{20_000 * (1 - rho**2) / (1 + rho**2):9.0f} {np.corrcoef(g.T)[0, 1]:14.3f}")
```

Expected output:

```text
 rho  lag-1 autocorr  (theory)    ESS  (theory)   corr(x1, x2)
0.50           0.250     0.250   11790     12000          0.497
0.90           0.814     0.810    2113      2099          0.901
0.99           0.981     0.980     250       201          0.990
```

Measured and theoretical values agree, and they show Gibbs's weakness: with strongly correlated coordinates, each conditional is narrow, so the sampler takes tiny axis-aligned steps along a diagonal ridge. At ρ = 0.99 the 20,000 draws are worth about 200 independent ones (the estimate, 250, is itself noisy when ESS is that small). Reparameterizing to remove the correlation, or updating correlated variables together in a block, fixes it.

### Step 5: Gibbs for a normal model with unknown mean and variance

Fifteen observations from N(5, 2²). The model is yᵢ ~ N(μ, σ²) with the conjugate prior μ | σ² ~ N(μ₀, σ²/κ₀), σ² ~ InvGamma(a₀, b₀), using μ₀ = 0, κ₀ = 0.1 and a₀ = b₀ = 2. Multiplying prior and likelihood and keeping the terms in one variable gives the two full conditionals, which are standard distributions:

```text
μ  | σ², y  ~  N( (κ₀μ₀ + n ȳ)/(κ₀ + n),  σ²/(κ₀ + n) )
σ² | μ,  y  ~  InvGamma( a₀ + (n + 1)/2,  b₀ + ½[ κ₀(μ − μ₀)² + Σᵢ (yᵢ − μ)² ] )
```

This model is chosen because its exact posterior is also known ([Murphy 2007](#references)): with κ_n = κ₀ + n, μ_n = (κ₀μ₀ + nȳ)/κ_n, a_n = a₀ + n/2 and b_n = b₀ + ½Σ(yᵢ − ȳ)² + κ₀n(ȳ − μ₀)²/(2κ_n), the marginal of σ² is InvGamma(a_n, b_n) and the marginal of μ is a Student t with 2a_n degrees of freedom, location μ_n and scale sqrt(b_n/(a_n κ_n)). In real problems you would not have this, and that is the point of MCMC.

```python
from mcmc_samplers import gibbs_normal_model

y = np.random.default_rng(4).normal(5.0, 2.0, 15)
mu0, kappa0, a0, b0 = 0.0, 0.1, 2.0, 2.0
draws = gibbs_normal_model(y, mu0, kappa0, a0, b0, 20_000, np.random.default_rng(5))[500:]

n, ybar = y.size, y.mean()
kn, an = kappa0 + n, a0 + n / 2
mn = (kappa0 * mu0 + n * ybar) / kn
bn = b0 + 0.5 * np.sum((y - ybar) ** 2) + kappa0 * n * (ybar - mu0) ** 2 / (2 * kn)
mu_exact = stats.t(df=2 * an, loc=mn, scale=np.sqrt(bn / (an * kn)))
s2_exact = stats.invgamma(an, scale=bn)
print(f"data mean {ybar:.3f}, data sd {y.std(ddof=1):.3f}")
for name, col, ex in [("mu", 0, mu_exact), ("sigma^2", 1, s2_exact)]:
    d = draws[:, col]
    print(f"{name:8s} mean {d.mean():.3f} (exact {ex.mean():.3f})   95% interval "
          f"{np.round(np.quantile(d, [0.025, 0.975]), 3)} (exact {np.round(ex.ppf([0.025, 0.975]), 3)})   "
          f"ESS {effective_sample_size(d):.0f}")
```

Expected output:

```text
data mean 4.887, data sd 2.035
mu       mean 4.858 (exact 4.855)   95% interval [3.87  5.841] (exact [3.864 5.846])   ESS 18363
sigma^2  mean 3.782 (exact 3.784)   95% interval [1.963 7.258] (exact [1.958 7.222])   ESS 16742
```

Both marginals match the exact posterior to the second decimal. Here μ and σ² are nearly uncorrelated in the posterior, so the Gibbs chain is almost independent: ESS is close to the 19,500 draws. Contrast Step 4.

### Step 6: diagnostics that catch a failure

First, validate the ESS estimator on an AR(1) process, where τ = (1 + φ)/(1 − φ) is known exactly.

```python
from mcmc_samplers import integrated_autocorr_time

r = np.random.default_rng(6)
for phi in [0.0, 0.5, 0.9]:
    x = np.empty(50_000)
    x[0] = 0.0
    for t in range(1, x.size):
        x[t] = phi * x[t - 1] + r.standard_normal()
    print(f"phi = {phi}: estimated tau {integrated_autocorr_time(x):6.2f}, exact {(1 + phi) / (1 - phi):6.2f}")
```

Expected output:

```text
phi = 0.0: estimated tau   1.00, exact   1.00
phi = 0.5: estimated tau   3.03, exact   3.00
phi = 0.9: estimated tau  20.43, exact  19.00
```

The estimates are close; at φ = 0.9 the 7% error reflects that τ itself is estimated from a finite chain, so treat ESS as accurate to perhaps 10 to 20%, not to the last digit.

Now a target that breaks a random walk: an equal mixture of N(−4, 1) and N(4, 1). The two modes are separated by a valley whose density is about 2e⁻⁸ ≈ 0.0007 times the peaks. We run four chains from −6, −3, 3 and 6.

```python
from mcmc_samplers import split_rhat


def log_bimodal(x):
    return np.logaddexp(stats.norm.logpdf(x[0], -4, 1), stats.norm.logpdf(x[0], 4, 1))


for step in [0.5, 6.0]:
    chains = np.array([rw_metropolis(log_bimodal, [s], 5000, step, np.random.default_rng(10 + i))[0][1000:, 0]
                       for i, s in enumerate([-6.0, -3.0, 3.0, 6.0])])
    print(f"step {step}: R-hat {split_rhat(chains):.3f}, chain means {np.round(chains.mean(axis=1), 2)}, "
          f"overall mean {chains.mean():.2f} (true 0)")
```

Expected output:

```text
step 0.5: R-hat 4.400, chain means [-3.99 -3.87  4.08  4.1 ], overall mean 0.08 (true 0)
step 6.0: R-hat 1.002, chain means [-0.22  0.31 -0.06 -0.1 ], overall mean -0.02 (true 0)
```

With step 0.5 every chain stays in the mode where it started. Each chain on its own looks healthy (a bell-shaped histogram with standard deviation about 1, ESS 120 to 230 per chain), and a single chain would report a posterior mean of −4 or 4 with confidence. Only the comparison across chains exposes the problem: R̂ = 4.4. The overall mean comes out near 0 only because we placed two chains in each mode; with three chains on one side it would be wrong, so a large R̂ means "do not report anything", not "average the chains". With step 6 the chains jump between modes, agree with each other and R̂ = 1.002. In real problems large steps are rarely enough to cross modes; remedies include tempering methods and reparameterization, and sometimes the honest answer is that the posterior is multimodal and needs a different model.

### Step 7: sampling over trees (a small BART)

MCMC is not only for parameters in a formula. Bayesian additive regression trees (BART) put a posterior over a sum of small trees, and sample it with exactly the machinery of this chapter. The model is y = t₁(x) + t₂(x) + ... + t_K(x) + noise, where every tree is deliberately weak. The sampler sweeps over the trees:

1. Take tree k and form its **partial residual**: y minus the current predictions of the other K − 1 trees.
2. Propose a small change to the structure of tree k (grow a split, prune one, or move one). Accept it with the Metropolis-Hastings rule, scoring each candidate by how well it explains the partial residual. Because the leaf values have a Gaussian prior, they can be integrated out, so the score is a closed-form marginal likelihood.
3. Draw the leaf values of tree k from their Gaussian conditional posterior (a Gibbs step), then draw the noise variance from its inverse-gamma conditional.

Record the summed prediction after every sweep, drop the first L sweeps as burn-in, and average the rest. Quantiles of the stored predictions give pointwise posterior intervals for free.

Two things keep it from overfitting. The prior on the tree structure makes deep splits unlikely, and the prior on leaf values shrinks each tree towards 0 by an amount that grows with K, so no single tree can explain much (the same idea as the small learning rate of boosting, [6.12](../../06-classical-ml/12-gradient-boosting/README.md)). The chain also moves by small steps, so more sweeps add samples to the average rather than more flexibility. Our `bart_lite.py` is a simplified version for one input: trees have depth at most 2, each slot picks a cut from a grid of 25 quantiles, and the proposal redraws one slot. The full priors and proposals of [Chipman, George and McCulloch (2010)](#references) are more elaborate and handle many inputs. The test below uses a sine plus a slope with noise sd 0.3, so the best possible test MSE is the noise variance 0.09.

```python
from bart_lite import bart_fit, stump_test_mse

f_true = lambda x: np.sin(2 * np.pi * x) + 0.5 * x
rb = np.random.default_rng(20)
x_tr = rb.uniform(0, 1, 100)
y_tr = f_true(x_tr) + 0.3 * rb.standard_normal(100)
x_te = np.linspace(0, 1, 400)
y_te = f_true(x_te) + 0.3 * np.random.default_rng(21).standard_normal(400)

_, pred, sig = bart_fit(x_tr, y_tr, x_te, n_trees=20, n_iter=1000, seed=0)
burn = 200
mse = lambda p: np.mean((y_te - p) ** 2)
print(f"one stump:                       test MSE {stump_test_mse(x_tr, y_tr, x_te, y_te):.3f}")
print(f"a single sweep (the last one):   test MSE {mse(pred[-1]):.3f}")
for T in (300, 500, 1000):
    print(f"posterior mean, sweeps {burn}-{T}:   test MSE {mse(pred[burn:T].mean(axis=0)):.3f}")
lo, hi = np.quantile(pred[burn:], [0.05, 0.95], axis=0)
inside = np.mean((f_true(x_te) >= lo) & (f_true(x_te) <= hi))
print(f"noise sd: posterior mean {sig[burn:].mean():.2f}, 90% interval "
      f"({np.quantile(sig[burn:], 0.05):.2f}, {np.quantile(sig[burn:], 0.95):.2f}), true 0.30")
print(f"true curve inside the 90% pointwise band at {inside:.0%} of the test points")
```

Expected output:

```text
one stump:                       test MSE 0.166
a single sweep (the last one):   test MSE 0.115
posterior mean, sweeps 200-300:   test MSE 0.091
posterior mean, sweeps 200-500:   test MSE 0.091
posterior mean, sweeps 200-1000:   test MSE 0.091
noise sd: posterior mean 0.31, 90% interval (0.28, 0.36), true 0.30
true curve inside the 90% pointwise band at 90% of the test points
```

The posterior mean is about as good as any method can be here (the noise floor is 0.09), roughly half the error of the best single stump, and a single sweep is worse than the average because one draw carries sampling noise. The key line is the sequence over T: extending the chain from 300 to 1000 sweeps does not raise the error, which is the "iterations do not overfit" property. Contrast boosting, where more rounds keep fitting the training noise until you stop early. The noise estimate recovers the true 0.3, and the band shows where the model is unsure. The 90% band contains the true curve at 90% of the test points here, but that is one dataset and one seed: pointwise credible intervals from a flexible prior are calibrated on average over the prior, not at every x, so do not expect exactly 90% each time. Check convergence with several seeds and split R̂ as in Step 6 before trusting a band.

## Use it

Check the autocorrelation function against statsmodels and the posterior against SciPy's exact distributions:

```python
from statsmodels.tsa.stattools import acf

g = gibbs_bivariate_normal(0.9, 5000, np.random.default_rng(7))[:, 0]
print("our autocorrelation equals statsmodels acf:", np.allclose(autocorrelation(g, 40), acf(g, nlags=40, fft=True)))
ks = stats.kstest(draws[::20, 0], mu_exact.cdf)          # thin to roughly independent draws for the test
print(f"KS test of the Gibbs draws of mu against the exact t posterior: p = {ks.pvalue:.2f}")
```

Expected output:

```text
our autocorrelation equals statsmodels acf: True
KS test of the Gibbs draws of mu against the exact t posterior: p = 0.34
```

The Kolmogorov-Smirnov test assumes independent draws, so we thin to every 20th draw before using it; thinning is for that test only, since it throws information away (Exercise 4).

In practice you would write the model in a probabilistic programming language and let it run NUTS, with ArviZ for diagnostics. PyMC and ArviZ are not in this book's requirements, so the following is optional and not run:

```python
# no-run
import arviz as az   # pip install pymc arviz
import pymc as pm

with pm.Model():
    p = pm.Beta("p", alpha=2, beta=2)
    pm.Binomial("k", n=20, p=p, observed=7)
    idata = pm.sample(draws=2000, chains=4, random_seed=0)   # NUTS, with warm-up tuning
print(az.summary(idata))   # mean, sd, HDI, MCSE, ess_bulk, ess_tail, r_hat
```

The summary columns are exactly the quantities built here: posterior mean and standard deviation, Monte Carlo standard error, bulk and tail ESS, and (rank-normalized, split) R̂.

For real problems with many inputs, use a maintained BART implementation. `pymc-bart` is the PyMC wrapper, and it is not in this book's requirements, so the sketch is optional and not run:

```python
# no-run
import pymc as pm
import pymc_bart as pmb   # pip install pymc-bart

with pm.Model():
    mu = pmb.BART("mu", X, y, m=50)          # a sum of 50 trees
    pm.Normal("y_obs", mu=mu, sigma=pm.HalfNormal("sigma", 1), observed=y)
    idata = pm.sample(1000, random_seed=0)
```

## Common mistakes

- **Running one chain.** A single chain stuck in one mode looks converged (Step 6). Run at least four chains from dispersed starts and check R̂ < 1.01.
- **Reading the acceptance rate as quality.** 97% acceptance gave 69 effective draws out of 19,000 in Step 3. Report ESS, not acceptance.
- **Forgetting the Hastings correction.** With an asymmetric proposal (for example, a random walk on log θ, or an independence sampler) you must include q(x | x')/q(x' | x), plus the Jacobian if you change variables, or the chain targets the wrong distribution.
- **Dropping rejected steps.** When a proposal is rejected the current state must be recorded again. Keeping only "new" states over-weights low-density regions.
- **Thinning to "improve" the chain.** Keeping every k-th draw reduces correlation but also discards information; the ESS of the thinned chain is never larger than that of the full chain. Thin only to save memory.

## Summary

- MCMC builds a Markov chain whose stationary distribution is the target; ergodic averages of its states estimate posterior expectations without knowing the normalizing constant.
- Metropolis-Hastings: propose x' ~ q(· | x), accept with min(1, p̃(x')q(x | x')/(p̃(x)q(x' | x))). Detailed balance holds because π(x)T(x' | x) = min(π(x)q(x' | x), π(x')q(x | x')).
- Gibbs sampling draws each coordinate from its full conditional; it is MH with acceptance 1 and struggles when coordinates are strongly correlated (lag-1 autocorrelation ρ² for a bivariate normal).
- ESS = N/τ with τ = 1 + 2Σρ_t; the Monte Carlo standard error is sd/√ESS. Tune random-walk steps for ESS (acceptance about 0.44 in 1-D, 0.234 in high dimension).
- Run several chains from dispersed starts, discard warm-up, and require split R̂ near 1 (below 1.01) before reporting.
- A posterior over a sum of small trees (BART) is sampled by sweeping over the trees: Metropolis-Hastings on one tree's structure given the partial residual, then Gibbs draws of leaf values and the noise variance. Priors that keep trees shallow and leaves small, plus averaging after burn-in, stop it from overfitting as sweeps accumulate (Step 7).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H., Teller, E. (1953). Equation of state calculations by fast computing machines. *The Journal of Chemical Physics*, 21(6), 1087–1092. https://doi.org/10.1063/1.1699114
- Hastings, W. K. (1970). Monte Carlo sampling methods using Markov chains and their applications. *Biometrika*, 57(1), 97–109. https://doi.org/10.1093/biomet/57.1.97
- Geman, S., Geman, D. (1984). Stochastic relaxation, Gibbs distributions, and the Bayesian restoration of images. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 6(6), 721–741. https://doi.org/10.1109/TPAMI.1984.4767596
- Gelfand, A. E., Smith, A. F. M. (1990). Sampling-based approaches to calculating marginal densities. *Journal of the American Statistical Association*, 85(410), 398–409. https://doi.org/10.1080/01621459.1990.10476213
- Geyer, C. J. (1992). Practical Markov chain Monte Carlo. *Statistical Science*, 7(4), 473–483. https://doi.org/10.1214/ss/1177011137
- Gelman, A., Rubin, D. B. (1992). Inference from iterative simulation using multiple sequences. *Statistical Science*, 7(4), 457–472. https://doi.org/10.1214/ss/1177011136
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., Rubin, D. B. (2013). *Bayesian Data Analysis*, 3rd ed. CRC Press. Chapters 11 and 12.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: an improved R-hat for assessing convergence of MCMC. *Bayesian Analysis*, 16(2), 667–718. https://doi.org/10.1214/20-BA1221
- Roberts, G. O., Gelman, A., Gilks, W. R. (1997). Weak convergence and optimal scaling of random walk Metropolis algorithms. *The Annals of Applied Probability*, 7(1), 110–120. https://doi.org/10.1214/aoap/1034625254
- Roberts, G. O., Rosenthal, J. S. (2001). Optimal scaling for various Metropolis-Hastings algorithms. *Statistical Science*, 16(4), 351–367. https://doi.org/10.1214/ss/1015346320
- Robert, C. P., Casella, G. (2004). *Monte Carlo Statistical Methods*, 2nd ed. Springer. https://doi.org/10.1007/978-1-4757-4145-2
- Duane, S., Kennedy, A. D., Pendleton, B. J., Roweth, D. (1987). Hybrid Monte Carlo. *Physics Letters B*, 195(2), 216–222. https://doi.org/10.1016/0370-2693(87)91197-X
- Neal, R. M. (2011). MCMC using Hamiltonian dynamics. In Brooks, S., Gelman, A., Jones, G., Meng, X.-L. (eds.), *Handbook of Markov Chain Monte Carlo*, chapter 5. CRC Press. https://arxiv.org/abs/1206.1901
- Hoffman, M. D., Gelman, A. (2014). The No-U-Turn sampler: adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15, 1593–1623. https://jmlr.org/papers/v15/hoffman14a.html
- Murphy, K. P. (2007). Conjugate Bayesian analysis of the Gaussian distribution. Technical note. https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Chapter 11.
- Murphy, K. P. (2023). *Probabilistic Machine Learning: Advanced Topics*. MIT Press. Chapters 11 and 12. https://probml.github.io/pml-book/book2.html
- Chipman, H. A., George, E. I., McCulloch, R. E. (2010). BART: Bayesian additive regression trees. *The Annals of Applied Statistics*, 4(1), 266–298. https://doi.org/10.1214/09-AOAS285
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 8.2.4, "Bayesian additive regression trees".
