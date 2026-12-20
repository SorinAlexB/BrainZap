# 3.20 Moment generating functions, transformations and order statistics

> Track: **Deep** · Time: ~75 min · Prerequisites: [3.5 Common distributions](../05-common-distributions/README.md), [3.3 Random variables and distributions](../03-random-variables/README.md), [2.9 Derivatives](../../02-math-foundations/09-derivatives/README.md)
>
> You will be able to: read moments off a moment generating function, use MGFs to find the distribution of a sum of independent variables, compute a convolution numerically, apply the change-of-variables formula (lognormal, Box-Muller), describe the order statistics of uniforms as Beta distributions, solve exponential races, and use the Beta-Gamma connection.

**Origin.** Generating functions go back to de Moivre and Laplace (18th century); the uniqueness theorem for MGFs and characteristic functions was made rigorous in the early 20th century. The Box-Muller transform is [Box and Muller 1958](#references). Order statistics and their Beta distributions are classical ([David and Nagaraja 2003](#references)); the "bank and post office" story for the Beta-Gamma connection is from [Blitzstein and Hwang 2019](#references), chapters 6, 7 and 8, which this chapter follows with simulations.

## Why this matters

Many ML quantities are sums, maxima, minima or transformations of random variables: a loss summed over a batch, the best of k sampled answers, the time until the first of many servers fails, a log-transformed target, the noise injected by a sampler. MGFs give the distribution of sums in one line; the change-of-variables formula is the core of normalising flows ([9.9](../../09-architectures/09-normalizing-flows/README.md)) and of every sampler that turns uniforms into something else; order statistics describe best-of-n sampling, quantiles and extreme values; exponential races are the maths behind the Gumbel-max trick and Poisson processes.

## Intuition

An MGF packs all moments of a distribution into one function, and independence turns sums into products of MGFs, which is far easier than integrating densities. A transformation stretches and squeezes probability mass; the density must change by the stretch factor so the total stays 1. Sorting a sample turns n identical uniforms into n different, predictable distributions.

```mermaid
flowchart LR
  rv([Random variables]):::client --> q{"What do you need?"}
  q -->|"distribution of a sum"| mgf[Multiply MGFs,<br/>or convolve densities]:::service
  q -->|"distribution of g(X)"| cov[Change of variables:<br/>f_X at the inverse times the Jacobian]:::service
  q -->|"min, max, k-th smallest"| ord[Order statistics:<br/>Beta for uniforms, Exp race for exponentials]:::service
  mgf --> id[Recognise the MGF,<br/>name the distribution]:::data
  cov --> samp[Samplers and flows]:::data
  ord --> best[Best-of-n, quantiles,<br/>first failure]:::data
  mgf -->|"heavy tails"| none[MGF does not exist:<br/>use characteristic functions]:::risk
  cov -->|"forget the Jacobian"| bad[Density does not<br/>integrate to 1]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Sums go through MGFs or convolutions, functions through the change-of-variables formula, and sorted samples through order statistics.

## The idea, precisely

**MGF.** $M_X(t) = E[e^{tX}]$, when finite near 0. Its derivatives at 0 are the moments: $M_X^{(k)}(0) = E[X^k]$. If two MGFs agree near 0, the distributions are equal. For independent $X, Y$: $M_{X+Y}(t) = M_X(t)M_Y(t)$. Examples: Normal $e^{\mu t + \sigma^2 t^2/2}$, Exponential($\lambda$) $\frac{\lambda}{\lambda - t}$, Poisson($\lambda$) $e^{\lambda(e^t - 1)}$. A sum of $k$ independent Exp($\lambda$) has MGF $(\frac{\lambda}{\lambda - t})^k$: Gamma($k, \lambda$).

**Convolution.** For independent continuous $X, Y$: $f_{X+Y}(z) = \int f_X(x) f_Y(z - x)\,dx$.

**Change of variables.** For monotone differentiable $g$ and $Y = g(X)$: $f_Y(y) = f_X(g^{-1}(y))\left|\frac{d}{dy}g^{-1}(y)\right|$; in several dimensions, the absolute determinant of the Jacobian of the inverse.

**Order statistics.** For $n$ i.i.d. Uniform(0, 1), the $k$-th smallest $U_{(k)} \sim \text{Beta}(k, n - k + 1)$, with mean $\frac{k}{n+1}$. For independent $T_i \sim \text{Exp}(\lambda_i)$, $\min_i T_i \sim \text{Exp}(\sum \lambda_i)$ and $P(T_j \text{ is the minimum}) = \lambda_j / \sum \lambda_i$.

**Beta-Gamma.** If $X \sim \text{Gamma}(a)$ and $Y \sim \text{Gamma}(b)$ are independent, then $\frac{X}{X+Y} \sim \text{Beta}(a, b)$, independent of $X + Y \sim \text{Gamma}(a + b)$.

## Build it

The code is in [`src/mgf_transforms.py`](src/mgf_transforms.py).

### Step 1: moments from MGFs

```python
import numpy as np
from mgf_transforms import *

for name in ["normal", "exponential", "poisson"]:
    m = moments_from_mgf(MGFS[name], 4 if name != "poisson" else 3)
    print(f"{name:12} E[X^k], k = 1..: " + ", ".join(f"{v:.3f}" for v in m))
x = np.random.default_rng(0).exponential(1.0, 100_000)
print(f"empirical MGF of Exp(1) at t = 0.3: {empirical_mgf(x, 0.3):.4f}; exact {MGFS['exponential'](0.3):.4f}")
```

Expected output:

```text
normal       E[X^k], k = 1..: 0.000, 1.000, 0.000, 3.000
exponential  E[X^k], k = 1..: 1.000, 2.000, 6.002, 24.012
poisson      E[X^k], k = 1..: 1.000, 2.000, 5.001
empirical MGF of Exp(1) at t = 0.3: 1.4279; exact 1.4286
```

The standard normal has moments 0, 1, 0, 3 (kurtosis 3); Exp(1) has $k!$; Poisson(1) has 1, 2, 5 (the Bell numbers). Each came from differentiating one function at zero, with no integrals.

### Step 2: sums by MGF and by convolution

The sum of an Exp(1) and an independent Gamma(2) should be Gamma(3), since the MGFs multiply to $(1 - t)^{-3}$. Check with a numerical convolution and a Poisson sum.

```python
grid = np.linspace(0, 20, 4001)
conv = convolve_densities(lambda v: gamma_pdf(v, 1), lambda v: gamma_pdf(v, 2), grid)
print(f"max |convolution - Gamma(3) density|: {np.abs(conv - gamma_pdf(grid, 3)).max():.4f}")
t = 0.4
print(f"MGF product {MGFS['poisson'](t, 2) * MGFS['poisson'](t, 3):.4f} = Poisson(5) MGF {MGFS['poisson'](t, 5):.4f}")
rng = np.random.default_rng(1)
s = rng.poisson(2, 100_000) + rng.poisson(3, 100_000)
print(f"simulated Poisson(2) + Poisson(3): mean {s.mean():.3f}, variance {s.var():.3f} (Poisson(5): 5, 5)")
```

Expected output:

```text
max |convolution - Gamma(3) density|: 0.0009
MGF product 11.6946 = Poisson(5) MGF 11.6946
simulated Poisson(2) + Poisson(3): mean 4.996, variance 4.992 (Poisson(5): 5, 5)
```

The convolution integral and the MGF product give the same answer; the MGF route is one multiplication. Sums of independent Poissons stay Poisson, of exponentials become Gamma, of normals stay normal; each follows from the product of MGFs.

### Step 3: change of variables

```python
y = np.array([0.5, 1.0, 2.0, 4.0])
samples = np.exp(np.random.default_rng(2).normal(size=200_000))
hist, edges = np.histogram(samples, bins=np.linspace(0.1, 5, 50), density=True)
centres = (edges[1:] + edges[:-1]) / 2
print("lognormal density at", y, "->", np.round(lognormal_density(y), 4))
print(f"max |histogram - formula| on (0.1, 5): {np.abs(hist * np.mean((samples > 0.1) & (samples < 5)) - lognormal_density(centres)).max():.4f}")
a, b = box_muller(200_000)
print(f"Box-Muller: mean {a.mean():.3f}, sd {a.std():.3f}, fourth moment {np.mean(a ** 4):.3f}, corr(X, Y) {np.corrcoef(a, b)[0, 1]:.4f}")
```

Expected output:

```text
lognormal density at [0.5 1.  2.  4. ] -> [0.6275 0.3989 0.1569 0.0382]
max |histogram - formula| on (0.1, 5): 0.0100
Box-Muller: mean 0.004, sd 0.999, fourth moment 2.988, corr(X, Y) 0.0019
```

The lognormal density is the normal density at $\log y$ times $1/y$, the stretch factor of the log; the histogram of $e^Z$ matches it. Box-Muller turns two uniforms into two independent standard normals: the Jacobian of the polar change of coordinates is exactly what makes them normal and independent. Normalising flows stack many such invertible maps and track the log-determinant of each Jacobian.

### Step 4: order statistics

Sort 5 uniforms; the $k$-th smallest should be Beta($k$, $6 - k$).

```python
O = uniform_order_stats(5, 100_000)
for k in range(1, 6):
    mean, var = beta_mean_var(k, 6 - k)
    print(f"U({k}): simulated mean {O[:, k - 1].mean():.4f}, var {O[:, k - 1].var():.5f};  Beta({k},{6 - k}): {mean:.4f}, {var:.5f}")
```

Expected output:

```text
U(1): simulated mean 0.1663, var 0.01980;  Beta(1,5): 0.1667, 0.01984
U(2): simulated mean 0.3334, var 0.03177;  Beta(2,4): 0.3333, 0.03175
U(3): simulated mean 0.5002, var 0.03553;  Beta(3,3): 0.5000, 0.03571
U(4): simulated mean 0.6672, var 0.03166;  Beta(4,2): 0.6667, 0.03175
U(5): simulated mean 0.8335, var 0.01972;  Beta(5,1): 0.8333, 0.01984
```

On average, the 5 sorted uniforms split the interval into 6 equal gaps. The maximum of n uniforms is Beta(n, 1), with mean n/(n+1): this is why the best of n samples improves quickly at first and then slowly, as in best-of-n decoding and random hyperparameter search.

### Step 5: exponential races and the Beta-Gamma story

Three servers fail at exponential rates 1, 2 and 3 per year. When does the first failure happen, and which server fails first?

```python
first, winner = exponential_race([1, 2, 3], 100_000)
print(f"time to first failure: mean {first.mean():.4f} (1/6 = {1 / 6:.4f})")
print("share of races won by each server:", np.round(np.bincount(winner) / len(winner), 3), "(1/6, 2/6, 3/6)")
ratio, total = beta_from_gammas(2, 3, 100_000)
print(f"X/(X+Y): mean {ratio.mean():.4f}, var {ratio.var():.5f}; Beta(2,3): {beta_mean_var(2, 3)}; "
      f"corr with X+Y {np.corrcoef(ratio, total)[0, 1]:.4f}")
```

Expected output:

```text
time to first failure: mean 0.1658 (1/6 = 0.1667)
share of races won by each server: [0.167 0.331 0.502] (1/6, 2/6, 3/6)
X/(X+Y): mean 0.4004, var 0.04037; Beta(2,3): (0.4, 0.04); corr with X+Y -0.0057
```

The first failure comes at rate 1 + 2 + 3, and each server wins in proportion to its rate, which is the Gumbel-max sampling trick in disguise (sampling a category by racing exponential clocks). The share of total waiting time spent at the "bank" is Beta and independent of the total time, a fact used to build Dirichlet samples from Gammas.

## Use it

scipy.stats has every distribution here with exact moments and densities; checking our results against it:

```python
from scipy import stats
print("Beta(2,4) mean/var:", np.round(stats.beta(2, 4).stats("mv"), 5), " U(2) of 5:", round(O[:, 1].mean(), 4))
print("lognormal pdf at 2:", round(stats.lognorm(1).pdf(2.0), 4), "ours:", round(float(lognormal_density(np.array([2.0]))[0]), 4))
g = np.random.default_rng(3).gamma([1, 2, 3], size=(100_000, 3))
print("Dirichlet(1,2,3) via normalised Gammas, mean:", np.round((g / g.sum(1, keepdims=True)).mean(0), 3), "(1/6, 2/6, 3/6)")
```

Expected output:

```text
Beta(2,4) mean/var: [0.33333 0.03175]  U(2) of 5: 0.3334
lognormal pdf at 2: 0.1569 ours: 0.1569
Dirichlet(1,2,3) via normalised Gammas, mean: [0.166 0.334 0.5  ] (1/6, 2/6, 3/6)
```

NumPy's Dirichlet sampler does exactly the last line internally: normalised Gammas.

## Common mistakes

- **Assuming every distribution has an MGF.** Heavy-tailed ones (Cauchy, lognormal for t > 0) do not; characteristic functions always exist.
- **Multiplying MGFs of dependent variables.** The product rule needs independence.
- **Forgetting the Jacobian.** Without it, the transformed density does not integrate to 1.
- **Using the change-of-variables formula for non-monotone g without splitting.** Sum over all branches of the inverse.
- **Thinking the maximum of n samples is unbiased for the population maximum.** Its mean is n/(n+1) of the upper limit for uniforms.

## Summary

- MGFs encode all moments; independent sums multiply MGFs.
- Convolution gives the density of a sum directly and agrees with the MGF route.
- The change-of-variables formula includes the Jacobian; Box-Muller and normalising flows rely on it.
- Uniform order statistics are Beta; the minimum of exponentials is exponential with the summed rate.
- Gamma(a)/(Gamma(a) + Gamma(b)) is Beta(a, b), independent of the sum.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Box, G. E. P., Muller, M. E. (1958). A note on the generation of random normal deviates. *Annals of Mathematical Statistics*, 29(2), 610-611.
- David, H. A., Nagaraja, H. N. (2003). *Order Statistics*, 3rd ed. Wiley.
- Blitzstein, J. K., Hwang, J. (2019). *Introduction to Probability*, 2nd ed. CRC Press. Chapters 6 (MGFs), 8 (transformations, Beta-Gamma, order statistics). https://projects.iq.harvard.edu/stat110
- Maddison, C. J., Tarlow, D., Minka, T. (2014). A* sampling. *NeurIPS 2014* (the Gumbel-max trick and exponential races).
