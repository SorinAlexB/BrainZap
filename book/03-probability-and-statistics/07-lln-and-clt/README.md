# 3.7 Law of large numbers and the central limit theorem

> Track: **Core** · Time: ~75 min · Prerequisites: [3.4 Expectation, variance, covariance](../04-expectation-variance-covariance/README.md), [3.5 Common distributions](../05-common-distributions/README.md)
>
> You will be able to: prove Markov's and Chebyshev's inequalities and the weak law of large numbers, state the central limit theorem precisely, watch it happen in simulation and measure how fast, use it to put error bars on any average, and recognise when it fails.

**Origin.** Jacob Bernoulli proved the first law of large numbers, for the frequency of successes in repeated trials, in *Ars Conjectandi*, published posthumously in 1713. Abraham de Moivre found the normal approximation to the binomial in 1733, Laplace extended it around 1810, and the first rigorous general proofs came from Lyapunov (1901) and Lindeberg (1922). George Pólya named it the *central* limit theorem in 1920, central in the sense of fundamental ([Fischer 2011](#references)).

## Why this matters

Every time you report an accuracy measured on a test set, a mean latency, or a conversion rate, you are relying on two facts. The law of large numbers says the average of many independent measurements gets close to the true expectation. The central limit theorem says *how* close: the error is approximately normal with standard deviation σ/√n. Together they give you error bars on any average, tell you that 4 times more data halves the error, explain why mini-batch gradients are useful estimates of the full gradient, and justify most confidence intervals and tests in chapters [3.10](../10-confidence-intervals/README.md) and [3.11](../11-hypothesis-testing/README.md). They also have assumptions, and heavy-tailed data (incomes, file sizes, some losses) can break them.

## Intuition

Roll one die: any face from 1 to 6, flat distribution. Average two dice: values near 3.5 become more common, since many pairs give a middle total. Average ten dice: the averages pile up in a narrow bell around 3.5. Two things happen as you average more:

1. The spread shrinks. Averages of n dice have standard deviation 1.708/√n (1.708 = √(35/12) is one die's standard deviation).
2. The *shape* becomes the normal bell, whatever the shape you started with: flat (a die), skewed (waiting times), or two-valued (coin flips).

The first fact is the law of large numbers, the second the central limit theorem.

## The idea, precisely

Let X1, X2, ... be independent and identically distributed (i.i.d.) with mean μ and variance σ², and let X̄n = (X1 + ... + Xn)/n be the sample mean. By linearity and independence ([3.4](../04-expectation-variance-covariance/README.md)),

```text
E[X̄n] = μ,        Var[X̄n] = σ²/n,        sd[X̄n] = σ/√n   (the standard error)
```

**Markov's inequality.** For X ≥ 0 and a > 0, P(X ≥ a) ≤ E[X]/a. Proof: X ≥ a·1{X ≥ a} pointwise (where 1{·} is 1 when the event holds and 0 otherwise), so E[X] ≥ a·P(X ≥ a).

**Chebyshev's inequality.** Apply Markov to (X − μ)² with a = k²σ²:

```text
P(|X − μ| ≥ kσ) = P((X − μ)² ≥ k²σ²) ≤ E[(X − μ)²]/(k²σ²) = 1/k²
```

It holds for *every* distribution with finite variance, so it is loose for any particular one: it allows 25% outside 2σ, where a normal has 4.6%.

**Weak law of large numbers.** Chebyshev applied to X̄n, which has variance σ²/n:

```text
P(|X̄n − μ| ≥ ε) ≤ σ² / (n ε²)  →  0   as n → ∞, for every ε > 0
```

The sample mean *converges in probability* to μ. The *strong* law says more, that X̄n → μ with probability 1, and needs only E|X| < ∞; its proof is longer (see [Durrett 2019](#references)).

**Central limit theorem (Lindeberg–Lévy).** With i.i.d. Xi, finite μ and 0 < σ² < ∞, the standardised mean

```text
Zn = √n (X̄n − μ) / σ
```

satisfies P(Zn ≤ z) → Φ(z) for every z, where Φ is the standard normal CDF. This kind of limit, of the CDFs, is called *convergence in distribution*. In words: for large n, X̄n is approximately N(μ, σ²/n), and the sum X1 + ... + Xn is approximately N(nμ, nσ²).

**How large is large?** The Berry–Esseen theorem bounds the error. With ρ = E|X − μ|³,

```text
sup_z |P(Zn ≤ z) − Φ(z)| ≤ C ρ / (σ³ √n),     C ≤ 0.4748
```

(the constant is from [Shevtsova 2011](#references)). The error shrinks like 1/√n, and skewed or heavy-tailed distributions (large ρ/σ³) converge more slowly. A symmetric distribution such as a die looks normal by n = 10; an exponential still has visible skew at n = 30, because the skewness of X̄n is the skewness of X divided by √n.

**When it fails.** The CLT needs a finite variance; the LLN needs a finite mean. The Cauchy distribution, the ratio of two independent standard normals, has neither. The mean of n Cauchy variables has *exactly the same* Cauchy distribution as one of them, so averaging does not help at all. Real data with power-law tails (Pareto with shape α ≤ 2) has infinite variance and converges slowly or not at all.

**Error bars for any average.** Replace σ by the sample standard deviation s. Then X̄n ± 1.96·s/√n covers μ in about 95% of experiments, for large n. Applied to indicator variables this is the Monte Carlo standard error sqrt(p(1 − p)/n) from [3.1](../01-probability-basics/README.md).

## Build it

The functions live in [`src/lln_clt.py`](src/lln_clt.py).

### Step 1: tail bounds are true and loose

```python
import math

import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
x = rng.exponential(scale=1.0, size=1_000_000)          # mean 1, sd 1

for a in [2, 4, 8]:
    print(f"P(X >= {a}): actual {np.mean(x >= a):.5f}   Markov bound {1 / a:.3f}")
for k in [2, 3]:
    print(f"P(|X - 1| >= {k} sd): actual {np.mean(np.abs(x - 1) >= k):.5f}   Chebyshev {1 / k**2:.3f}"
          f"   normal would be {2 * stats.norm.sf(k):.5f}")
```

Expected output:

```text
P(X >= 2): actual 0.13526   Markov bound 0.500
P(X >= 4): actual 0.01835   Markov bound 0.250
P(X >= 8): actual 0.00036   Markov bound 0.125
P(|X - 1| >= 2 sd): actual 0.05000   Chebyshev 0.250   normal would be 0.04550
P(|X - 1| >= 3 sd): actual 0.01835   Chebyshev 0.111   normal would be 0.00270
```

The bounds always hold and are far from tight: they must hold for the worst possible distribution with this mean or variance. The exponential's right tail is fatter than a normal's (P(X ≥ 4) = e^(−4) ≈ 0.018 against 0.0013 for a normal 3σ above its mean), which is why its 3σ probability exceeds the normal's.

### Step 2: the law of large numbers, in one long run

```python
def running_mean(x):
    return np.cumsum(x) / np.arange(1, len(x) + 1)


rolls = rng.integers(1, 7, size=100_000)
rm = running_mean(rolls)
for n in [10, 100, 1_000, 10_000, 100_000]:
    bound = (35 / 12) / (n * 0.1 ** 2)
    print(f"n={n:>6}  mean so far = {rm[n - 1]:.4f}   Chebyshev: P(|error| >= 0.1) <= {min(1, bound):.4f}")
```

Expected output:

```text
n=    10  mean so far = 2.7000   Chebyshev: P(|error| >= 0.1) <= 1.0000
n=   100  mean so far = 3.6600   Chebyshev: P(|error| >= 0.1) <= 1.0000
n=  1000  mean so far = 3.6110   Chebyshev: P(|error| >= 0.1) <= 0.2917
n= 10000  mean so far = 3.5314   Chebyshev: P(|error| >= 0.1) <= 0.0292
n=100000  mean so far = 3.4987   Chebyshev: P(|error| >= 0.1) <= 0.0029
```

### Step 3: the central limit theorem, measured

Standardise the means of n draws and compare their distribution with N(0, 1) using the Kolmogorov–Smirnov distance from [3.3](../03-random-variables/README.md). Three very different starting shapes: a fair die (flat), Bernoulli(0.1) (two values, skewed), and the exponential (continuous, skewed).

```python
def standardized_means(sampler, n, reps, mu, sigma, seed=0):
    rng = np.random.default_rng(seed)
    draws = sampler(rng, (reps, n))
    return math.sqrt(n) * (draws.mean(axis=1) - mu) / sigma


def ks_to_normal(z):
    z = np.sort(z)
    i = np.arange(1, z.size + 1)
    f = stats.norm.cdf(z)
    return max(np.max(i / z.size - f), np.max(f - (i - 1) / z.size))


sources = {
    "die":         (lambda r, s: r.integers(1, 7, size=s), 3.5, math.sqrt(35 / 12)),
    "bernoulli.1": (lambda r, s: (r.random(s) < 0.1).astype(float), 0.1, math.sqrt(0.09)),
    "exponential": (lambda r, s: r.exponential(1.0, size=s), 1.0, 1.0),
}
print(f"{'n':>4} " + " ".join(f"{name:>12}" for name in sources))
for n in [1, 4, 16, 64, 256]:
    row = [ks_to_normal(standardized_means(f, n, 20_000, mu, sd, seed=n)) for f, mu, sd in sources.values()]
    print(f"{n:>4} " + " ".join(f"{d:>12.4f}" for d in row))
```

Expected output:

```text
   n          die  bernoulli.1  exponential
   1       0.1464       0.5285       0.1587
   4       0.0607       0.4027       0.0669
  16       0.0401       0.2137       0.0291
  64       0.0158       0.1020       0.0216
 256       0.0121       0.0506       0.0135
```

Every column falls toward 0, roughly halving each time n quadruples, the 1/√n rate. The die starts closest and the skewed sources lag. The Bernoulli distances stay larger because its means take only n + 1 distinct values, so their CDF is a staircase; with 20,000 repetitions, KS distances below about 0.01 are sampling noise.

### Step 4: Berry–Esseen against reality

For the exponential with rate 1, ρ = E|X − 1|³ = 12/e − 2 ≈ 2.415. Compute it numerically and compare the bound with the exact error, which we can get because the mean of n exponentials is exactly Gamma(n, rate n).

```python
from scipy import integrate

rho, _ = integrate.quad(lambda t: abs(t - 1) ** 3 * math.exp(-t), 0, np.inf)
print(f"rho = {rho:.4f}   12/e - 2 = {12 / math.e - 2:.4f}")
grid = np.linspace(-4, 6, 20_001)
for n in [4, 16, 64, 256]:
    exact = stats.gamma(a=n, scale=1 / n).cdf(1 + grid / math.sqrt(n))   # P(Zn <= z), exact
    err = np.max(np.abs(exact - stats.norm.cdf(grid)))
    print(f"n={n:>3}  exact sup error = {err:.4f}   Berry-Esseen bound = {0.4748 * rho / math.sqrt(n):.4f}")
```

Expected output:

```text
rho = 2.4146   12/e - 2 = 2.4146
n=  4  exact sup error = 0.0667   Berry-Esseen bound = 0.5732
n= 16  exact sup error = 0.0333   Berry-Esseen bound = 0.2866
n= 64  exact sup error = 0.0166   Berry-Esseen bound = 0.1433
n=256  exact sup error = 0.0083   Berry-Esseen bound = 0.0717
```

The bound is valid and about 8–9 times too pessimistic here, but it has the right 1/√n shape: the exact error also halves exactly when n quadruples.

### Step 5: the normal approximation to the binomial

A model gets 412 of 500 test examples right. If its true accuracy were 0.85, how likely is 412 or fewer? The count is Binomial(500, 0.85), approximately normal with mean 425 and standard deviation √(500·0.85·0.15) ≈ 7.98. Replacing k by k + 0.5 (the *continuity correction*) accounts for the binomial's bars having width 1.

```python
n, p, k = 500, 0.85, 412
mu, sd = n * p, math.sqrt(n * p * (1 - p))
print(f"exact binomial   P(X <= {k}) = {stats.binom.cdf(k, n, p):.4f}")
print(f"normal, no corr. P(X <= {k}) = {stats.norm.cdf((k - mu) / sd):.4f}")
print(f"normal, +0.5     P(X <= {k}) = {stats.norm.cdf((k + 0.5 - mu) / sd):.4f}")
```

Expected output:

```text
exact binomial   P(X <= 412) = 0.0610
normal, no corr. P(X <= 412) = 0.0517
normal, +0.5     P(X <= 412) = 0.0587
```

The continuity correction moves the approximation from 0.0517 to 0.0587, much closer to the exact 0.0610. The remaining gap is the skew of a binomial with p far from 1/2.

### Step 6: error bars on an average

The CLT interval mean ± 1.96·s/√n should cover the true mean in 95% of experiments. Test it on skewed exponential data at two sample sizes.

```python
def coverage(n, reps=20_000, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.exponential(1.0, size=(reps, n))
    m, s = data.mean(axis=1), data.std(axis=1, ddof=1)
    half = 1.96 * s / math.sqrt(n)
    return np.mean((m - half <= 1.0) & (1.0 <= m + half))


for n in [5, 20, 100, 1_000]:
    print(f"n={n:>5}: coverage of the 95% interval = {coverage(n, seed=n):.4f}")
```

Expected output:

```text
n=    5: coverage of the 95% interval = 0.8078
n=   20: coverage of the 95% interval = 0.9022
n=  100: coverage of the 95% interval = 0.9379
n= 1000: coverage of the 95% interval = 0.9458
```

For small n the interval covers less often than promised, because the skewed sample mean has not yet become normal and s is noisy. By n = 1,000 the promise is kept. Chapter [3.8](../08-sampling-and-bootstrap/README.md) shows the bootstrap, which handles such cases with fewer assumptions, and chapter [3.10](../10-confidence-intervals/README.md) the t-interval for small samples.

### Step 7: when averaging does nothing

```python
c = rng.standard_cauchy(size=1_000_000)
rm_c = running_mean(c)
for n in [10, 1_000, 100_000, 1_000_000]:
    print(f"n={n:>9,}  running mean of Cauchy draws = {rm_c[n - 1]:+.3f}")

means_of_100 = rng.standard_cauchy(size=(20_000, 100)).mean(axis=1)
iqr = np.subtract(*np.percentile(means_of_100, [75, 25]))
print(f"IQR of means of 100 Cauchy draws = {iqr:.3f}   (IQR of ONE Cauchy draw = 2.000)")
```

Expected output:

```text
n=       10  running mean of Cauchy draws = -0.168
n=    1,000  running mean of Cauchy draws = -23.777
n=  100,000  running mean of Cauchy draws = -0.381
n=1,000,000  running mean of Cauchy draws = +1.611
IQR of means of 100 Cauchy draws = 2.010   (IQR of ONE Cauchy draw = 2.000)
```

The running mean keeps jumping, because now and then a single draw is so large it drags the average away. The spread of a mean of 100 draws is the same as that of a single draw. No finite mean, no law of large numbers.

## Use it

You will not usually code the CLT itself; you will use its consequences. `scipy.stats` provides the standard error of the mean and normal intervals directly. Compare with the from-scratch helpers.

```python
from lln_clt import binomial_normal_approx, monte_carlo_interval

sample = np.random.default_rng(42).exponential(2.0, size=400)
m, lo, hi = monte_carlo_interval(sample)
print(f"ours:  mean {m:.4f}  95% interval [{lo:.4f}, {hi:.4f}]")
se = stats.sem(sample)                                    # s / sqrt(n), ddof=1
lo2, hi2 = stats.norm.interval(0.95, loc=sample.mean(), scale=se)
print(f"scipy: mean {sample.mean():.4f}  95% interval [{lo2:.4f}, {hi2:.4f}]  (stats.sem = {se:.4f})")
print(f"binomial approx with continuity: ours {binomial_normal_approx(412, 500, 0.85):.4f}")
```

Expected output:

```text
ours:  mean 1.9801  95% interval [1.7946, 2.1656]
scipy: mean 1.9801  95% interval [1.7946, 2.1656]  (stats.sem = 0.0946)
binomial approx with continuity: ours 0.0587
```

The two intervals agree. SciPy uses the exact 97.5% normal quantile 1.959964 where we used 1.96, a difference too small to show at four decimals.

## Common mistakes

- **Thinking the CLT makes the data normal.** It is the *average* (or sum) that becomes normal. The individual observations keep their distribution, so a normal-based outlier rule on raw skewed data is still wrong.
- **Trusting n = 30 as a universal threshold.** The textbook rule of thumb works for mild distributions. For skewed or heavy-tailed data (revenue per user, latencies) intervals can under-cover badly at n = 30 or even 1,000. Check with a simulation or the bootstrap.
- **Forgetting independence.** σ/√n assumes independent observations. Time series, repeated measurements of the same user, or clustered data have correlated errors, and the true standard error can be several times larger.
- **Averaging something with no mean.** Ratios of noisy quantities with denominators near zero can be Cauchy-like. If the running mean never settles, check the tails.
- **Confusing the 1/√n of the error with 1/n.** To halve the standard error you need four times the data, not twice.

## Summary

- E[X̄n] = μ and sd[X̄n] = σ/√n for i.i.d. data; Markov P(X ≥ a) ≤ E[X]/a; Chebyshev P(|X − μ| ≥ kσ) ≤ 1/k².
- Weak LLN: P(|X̄n − μ| ≥ ε) ≤ σ²/(nε²) → 0. The sample mean converges to the expectation.
- CLT: √n(X̄n − μ)/σ → N(0, 1) in distribution for any i.i.d. source with finite variance; the error is O(1/√n) (Berry–Esseen) and larger for skewed sources.
- Practical form: X̄n ± 1.96·s/√n is an approximate 95% interval for μ; check coverage when data is skewed or n is small.
- No finite variance or mean (Cauchy, Pareto with α ≤ 2): the CLT or even the LLN fails.

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Bernoulli, J. (1713). *Ars Conjectandi*. Thurneysen Brothers, Basel.
- Fischer, H. (2011). *A History of the Central Limit Theorem: From Classical to Modern Probability Theory*. Springer.
- Lindeberg, J. W. (1922). Eine neue Herleitung des Exponentialgesetzes in der Wahrscheinlichkeitsrechnung. *Mathematische Zeitschrift*, 15, 211–225.
- Shevtsova, I. (2011). On the absolute constants in the Berry–Esseen type inequalities for identically distributed summands. arXiv:1111.6554. https://arxiv.org/abs/1111.6554
- Durrett, R. (2019). *Probability: Theory and Examples*, 5th ed. Cambridge University Press. Chapters 2 (laws of large numbers) and 3 (central limit theorems).
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists*. O'Reilly. Chapter 2, "Sampling Distribution of a Statistic" and "Central Limit Theorem".
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 6.4.4, "Sums and Transformations of Random Variables". https://mml-book.com
