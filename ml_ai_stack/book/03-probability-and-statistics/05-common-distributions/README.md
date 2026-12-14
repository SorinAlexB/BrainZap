# 3.5 Common distributions

> Track: **Core** · Time: ~75 min · Prerequisites: [3.4 Expectation, variance, covariance](../04-expectation-variance-covariance/README.md)
>
> You will be able to: recognise the Bernoulli, binomial, geometric, Poisson, uniform, exponential, normal, gamma and beta distributions, state their means and variances, derive the binomial-to-Poisson limit, sample a normal from uniforms with Box–Muller, and use SciPy's distribution objects without parameter mix-ups.

**Origin.** Abraham de Moivre derived the normal curve in 1733 as an approximation to binomial probabilities; Gauss used it in 1809 as the law of measurement errors. Siméon Denis Poisson obtained his distribution in 1837 as a limit of the binomial, and Ladislaus Bortkiewicz made it famous in 1898 with counts of Prussian cavalrymen killed by horse kicks ([Stigler 1986](#references)).

## Why this matters

When you choose a loss function you choose a distribution, often without noticing. Mean squared error is the negative log-likelihood of normal noise; binary cross-entropy is the Bernoulli; softmax cross-entropy is the categorical; Poisson regression is for counts. Modelling click counts as normal predicts negative clicks, and modelling waiting times as normal predicts negative waits. A few distribution families cover most of what you will meet, and each comes from a simple story. Knowing the story tells you which one fits your data.

## Intuition

Each distribution answers a question about a repeated simple experiment:

```mermaid
flowchart LR
    B["Bernoulli(p): one yes/no trial"] -->|"count successes in n trials"| Bin["Binomial(n, p)"]
    B -->|"count trials until first success"| G["Geometric(p)"]
    Bin -->|"n large, p = λ/n small"| P["Poisson(λ): counts of rare events"]
    P -->|"time between events"| E["Exponential(λ): waiting time"]
    E -->|"sum of k waiting times"| Ga["Gamma(k, λ)"]
    Bin -->|"n large, standardised"| N["Normal(μ, σ²)"]
```

Flip a biased coin once: Bernoulli. Flip it n times and count heads: binomial. Flip until the first head: geometric. Count rare events (typos per page, requests per millisecond) when there are many opportunities each with a tiny chance: Poisson. Measure the time between those events: exponential. Add up many small independent effects: normal (the central limit theorem, chapter [3.7](../07-lln-and-clt/README.md)).

## The idea, precisely

The reference table. "Support" is the set of possible values.

| Distribution | Support | PMF or PDF | Mean | Variance | Typical use in ML |
| --- | --- | --- | --- | --- | --- |
| Bernoulli(p) | {0, 1} | pᵏ(1 − p)¹⁻ᵏ | p | p(1 − p) | binary labels, logistic regression |
| Binomial(n, p) | 0..n | C(n, k) pᵏ (1 − p)ⁿ⁻ᵏ | np | np(1 − p) | number of correct answers out of n |
| Geometric(p) | 1, 2, ... | (1 − p)ᵏ⁻¹ p | 1/p | (1 − p)/p² | retries until success |
| Poisson(λ) | 0, 1, 2, ... | λᵏ e^(−λ) / k! | λ | λ | counts per interval |
| Uniform(a, b) | [a, b] | 1/(b − a) | (a + b)/2 | (b − a)²/12 | random search, initialisation |
| Exponential(λ) | [0, ∞) | λ e^(−λx) | 1/λ | 1/λ² | waiting times, survival |
| Normal(μ, σ²) | ℝ | exp(−(x − μ)²/(2σ²)) / (σ√(2π)) | μ | σ² | noise, weights, errors |
| Gamma(k, λ) | (0, ∞) | λᵏ xᵏ⁻¹ e^(−λx) / Γ(k) | k/λ | k/λ² | positive skewed quantities, priors on rates |
| Beta(a, b) | (0, 1) | xᵃ⁻¹ (1 − x)ᵇ⁻¹ / B(a, b) | a/(a + b) | ab / ((a + b)²(a + b + 1)) | priors on probabilities |
| Weibull(β, η) | [0, ∞) | (β/η)(t/η)ᵝ⁻¹ e^(−(t/η)ᵝ) | η Γ(1 + 1/β) | η²[Γ(1 + 2/β) − Γ(1 + 1/β)²] | lifetimes, time to failure |

Γ is the gamma function (Γ(k) = (k − 1)! for whole numbers k) and B(a, b) = Γ(a)Γ(b)/Γ(a + b). The *categorical* distribution, one draw from K classes with probabilities p1..pK, generalises the Bernoulli; it is what a softmax layer outputs. Student's t distribution, a normal with heavier tails, appears in chapter [3.10](../10-confidence-intervals/README.md).

**Binomial mean and variance, without sums.** Write X = I1 + ... + In where Ii is 1 if trial i succeeds. Each Ii has mean p and variance p(1 − p). Linearity gives E[X] = np, and because the trials are independent the covariances vanish, so Var[X] = np(1 − p).

**Poisson as a limit.** Split an interval into n tiny pieces, each containing an event with probability p = λ/n, independently. The count is Binomial(n, λ/n), and as n → ∞,

```text
C(n, k) (λ/n)ᵏ (1 − λ/n)ⁿ⁻ᵏ  =  [n(n−1)···(n−k+1) / nᵏ] · (λᵏ / k!) · (1 − λ/n)ⁿ · (1 − λ/n)⁻ᵏ
                              →        1          · (λᵏ / k!) ·    e^(−λ)    ·       1
```

using (1 − λ/n)ⁿ → e^(−λ). So rare events among many opportunities are Poisson, and the mean equals the variance. If your count data has variance far above its mean (*overdispersion*), a Poisson model is wrong.

**Exponential: no memory.** For X ~ Exponential(λ), P(X > t) = e^(−λt), so

```text
P(X > s + t | X > s) = e^(−λ(s + t)) / e^(−λs) = e^(−λt) = P(X > t)
```

Having waited s minutes tells you nothing about the remaining wait. It is the only continuous distribution with this property. If events arrive as a *Poisson process* with rate λ (independent counts in disjoint intervals, Poisson(λt) in an interval of length t), the gaps between arrivals are independent Exponential(λ).

**Normal: the shape you will see most.** With Z = (X − μ)/σ, the *standardised* or *z*-value, Z ~ Normal(0, 1). The CDF Φ has no elementary formula; it is computed from the error function, Φ(z) = (1 + erf(z/√2))/2. About 68.3%, 95.4% and 99.7% of the probability lies within 1, 2 and 3 standard deviations of the mean, and 95% lies within ±1.96σ.

**Box–Muller.** Two independent standard normals (Z1, Z2) have joint density e^(−(z1² + z2²)/2)/(2π), which depends only on the radius. In polar coordinates the angle is uniform on [0, 2π) and R² is exponential with mean 2. Sampling both by inverse transform ([3.3](../03-random-variables/README.md)) gives

```text
R = sqrt(−2 ln U1),   Θ = 2π U2,   Z1 = R cos Θ,   Z2 = R sin Θ
```

two independent standard normals from two uniforms ([Box and Muller 1958](#references)). Library generators today mostly use faster methods (NumPy uses a ziggurat algorithm), but the result is the same distribution.

## Build it

The functions live in [`src/distributions_scratch.py`](src/distributions_scratch.py). Each step checks the from-scratch code against theory, and the Use it section checks it against SciPy.

### Step 1: PMFs that sum to 1, with the right moments

```python
import math

import numpy as np

from distributions_scratch import binomial_pmf, geometric_pmf, poisson_pmf


def moments(values, probs):
    values, probs = np.asarray(values, dtype=float), np.asarray(probs)
    mean = (values * probs).sum()
    return probs.sum(), mean, ((values - mean) ** 2 * probs).sum()


n, p, lam = 20, 0.3, 4.0
k = np.arange(0, 21)
print("binomial  total, mean, var:", np.round(moments(k, [binomial_pmf(i, n, p) for i in k]), 6),
      " theory:", round(n * p, 6), round(n * p * (1 - p), 6))
k = np.arange(1, 400)
print("geometric total, mean, var:", np.round(moments(k, [geometric_pmf(i, p) for i in k]), 6),
      " theory:", round(1 / p, 6), round((1 - p) / p ** 2, 6))
k = np.arange(0, 100)
print("poisson   total, mean, var:", np.round(moments(k, [poisson_pmf(i, lam) for i in k]), 6),
      " theory:", lam, lam)
```

Expected output:

```text
binomial  total, mean, var: [1.  6.  4.2]  theory: 6.0 4.2
geometric total, mean, var: [1.       3.333333 7.777778]  theory: 3.333333 7.777778
poisson   total, mean, var: [1. 4. 4.]  theory: 4.0 4.0
```

The geometric and Poisson supports are infinite, so the sums stop at 399 and 99; the probability beyond is below 10⁻⁶⁰ and invisible at six decimals.

`poisson_pmf` works with logarithms, exp(k ln λ − λ − ln k!), using `math.lgamma(k + 1)` = ln k!. Computing λᵏ and k! directly overflows a float once k passes about 170.

### Step 2: the binomial becomes Poisson

Hold the mean np = λ = 4 fixed and let n grow. Total variation distance, half the sum of absolute differences of the two PMFs, is the largest possible difference in probability that the two distributions can assign to any event.

```python
from distributions_scratch import total_variation

k = np.arange(0, 60)
poi = np.array([poisson_pmf(i, lam) for i in k])
for n_trials in [10, 100, 1_000, 10_000]:
    bino = np.array([binomial_pmf(i, n_trials, lam / n_trials) for i in k])
    print(f"n={n_trials:>6}  p={lam / n_trials:.4f}  TV(binomial, Poisson) = {total_variation(bino, poi):.5f}")
```

Expected output:

```text
n=    10  p=0.4000  TV(binomial, Poisson) = 0.12673
n=   100  p=0.0400  TV(binomial, Poisson) = 0.01024
n=  1000  p=0.0040  TV(binomial, Poisson) = 0.00100
n= 10000  p=0.0004  TV(binomial, Poisson) = 0.00010
```

The distance falls roughly tenfold for each tenfold increase in n, consistent with Le Cam's inequality, which guarantees that the total variation distance is at most np² = λp = λ²/n ([Le Cam 1960](#references)). That bound is 0.16 at n = 100; the true distance, 0.010, is smaller still.

### Step 3: Poisson counts from exponential waiting times

Generate arrivals with Exponential(λ) gaps and count how many fall in [0, 1]. If the story in the table is right, the counts are Poisson(λ).

```python
from distributions_scratch import poisson_by_arrivals

counts = poisson_by_arrivals(lam, 50_000, seed=0)
print(f"mean = {counts.mean():.4f}, variance = {counts.var():.4f}   (both should be {lam})")
for kk in range(0, 9, 2):
    print(f"P(N = {kk}): simulated {np.mean(counts == kk):.4f}   formula {poisson_pmf(kk, lam):.4f}")
```

Expected output:

```text
mean = 4.0032, variance = 3.9776   (both should be 4.0)
P(N = 0): simulated 0.0188   formula 0.0183
P(N = 2): simulated 0.1468   formula 0.1465
P(N = 4): simulated 0.1959   formula 0.1954
P(N = 6): simulated 0.1053   formula 0.1042
P(N = 8): simulated 0.0306   formula 0.0298
```

### Step 4: the exponential forgets

Wait times with mean 10 minutes (λ = 0.1). Compare the chance of waiting more than 5 more minutes, fresh and after already waiting 20.

```python
rng = np.random.default_rng(1)
waits = rng.exponential(scale=10.0, size=1_000_000)       # NumPy takes scale = 1/rate
fresh = np.mean(waits > 5)
already = waits[waits > 20]
later = np.mean(already > 25)
print(f"P(X > 5)           = {fresh:.4f}")
print(f"P(X > 25 | X > 20) = {later:.4f}   ({already.size:,} waits survived 20 min)")
print(f"theory e^(-0.5)    = {math.exp(-0.5):.4f}")
```

Expected output:

```text
P(X > 5)           = 0.6062
P(X > 25 | X > 20) = 0.6041   (134,688 waits survived 20 min)
theory e^(-0.5)    = 0.6065
```

### Step 5: normals from uniforms

```python
from distributions_scratch import box_muller, normal_cdf

z = box_muller(400_000, seed=2)
print(f"mean = {z.mean():+.4f}, sd = {z.std():.4f}")
for m in [1, 1.96, 2, 3]:
    print(f"within ±{m}: simulated {np.mean(np.abs(z) < m):.4f}   "
          f"Phi formula {normal_cdf(m) - normal_cdf(-m):.4f}")
half = len(z) // 2
print(f"corr(Z1, Z2) = {np.corrcoef(z[:half], z[half:])[0, 1]:+.4f}")
```

Expected output:

```text
mean = +0.0001, sd = 1.0009
within ±1: simulated 0.6828   Phi formula 0.6827
within ±1.96: simulated 0.9499   Phi formula 0.9500
within ±2: simulated 0.9545   Phi formula 0.9545
within ±3: simulated 0.9972   Phi formula 0.9973
corr(Z1, Z2) = +0.0020
```

The pairs (R cos Θ, R sin Θ) are uncorrelated as promised, and the 68–95–99.7 rule holds.



### Step 6: the Weibull distribution and the hazard rate

The exponential has a constant chance of failing in the next instant, whatever the age. Real parts wear out, and newborn units often die early. The **hazard rate** h(t) = f(t) / S(t) is the density of failing at age t among units that have survived to t (S(t) = P(T > t) is the survival function). The **Weibull** distribution with shape β and scale η has S(t) = exp(−(t/η)^β), so

```text
f(t) = (β/η) (t/η)^(β−1) exp(−(t/η)^β),    h(t) = (β/η) (t/η)^(β−1),    E[T] = η Γ(1 + 1/β)
```

The hazard is a power law in age. For β > 1 it rises (wear-out), for β = 1 it is the constant 1/η (the exponential of this chapter), and for β < 1 it falls (infant mortality: the early failures remove the weak units). Setting t = η gives S(η) = e^(−1) whatever β is, so η, the "characteristic life", is the age by which 63.2% of the units have failed.

To sample, invert the CDF F(t) = 1 − exp(−(t/η)^β). With U uniform on (0, 1), T = η (−ln U)^(1/β) is Weibull (U and 1 − U have the same distribution, so we may use either). Chapter [3.3](../03-random-variables/README.md) explains the inverse-transform trick.

```python
import numpy as np
from scipy import stats

from tail_models import weibull_cdf, weibull_hazard, weibull_mean, weibull_sample

ages = np.array([5.0, 20.0, 40.0, 80.0])
for beta in (0.6, 1.0, 2.5):
    print(f"beta={beta}: hazard at ages {ages.tolist()} ->", np.round(weibull_hazard(ages, beta, 40.0), 4))
print("fraction failed by eta (beta=0.6, 1, 2.5):", [round(float(weibull_cdf(40.0, b, 40.0)), 4) for b in (0.6, 1.0, 2.5)])

lifetimes = weibull_sample(5000, 1.8, 40.0, seed=1)
c_hat, loc_hat, eta_hat = stats.weibull_min.fit(lifetimes, floc=0)
print(f"fit: beta = {c_hat:.3f} (true 1.8), eta = {eta_hat:.2f} (true 40)")
print(f"sample mean {lifetimes.mean():.2f}  vs  eta*Gamma(1+1/beta) = {weibull_mean(1.8, 40.0):.2f}")
```

Expected output:

```text
beta=0.6: hazard at ages [5.0, 20.0, 40.0, 80.0] -> [0.0345 0.0198 0.015  0.0114]
beta=1.0: hazard at ages [5.0, 20.0, 40.0, 80.0] -> [0.025 0.025 0.025 0.025]
beta=2.5: hazard at ages [5.0, 20.0, 40.0, 80.0] -> [0.0028 0.0221 0.0625 0.1768]
fraction failed by eta (beta=0.6, 1, 2.5): [0.6321, 0.6321, 0.6321]
fit: beta = 1.801 (true 1.8), eta = 39.81 (true 40)
sample mean 35.39  vs  eta*Gamma(1+1/beta) = 35.57
```

The fit uses SciPy's `weibull_min` with the location pinned at 0 (`floc=0`); without that, the lifetime fit also tries to shift the origin and becomes unstable. SciPy calls the shape `c` and the scale `scale`. Life-data analysts read β off the hazard: a fitted β well above 1 says "schedule replacement", a β below 1 says "burn in the parts".

### Step 7: QQ plots by hand, and heavy tails

A **quantile-quantile (QQ) plot** compares the sorted data with the quantiles a model predicts. For a normal check: standardise the data (subtract the mean, divide by the standard deviation), sort it, and plot the i-th smallest value against Φ⁻¹((i − 0.5)/n), the normal quantile that i-th of n points would sit at. Normal data fall on the line y = x. Standardising rescales the data but does not make it normal: it changes the units of the axes, not the shape of the cloud.

Reading the picture: a **S-shape** (points above the line on the right and below it on the left) means tails heavier than normal; a **bow** (a curve) means skew, as in lognormal data; a straight line with a different slope or offset means a different mean or spread, which standardising would have removed. SciPy's `stats.probplot` uses slightly different plotting positions, called Filliben's, so `plotting_positions(n, "filliben")` reproduces its x-axis exactly while `"hazen"`, the (i − 0.5)/n rule, differs only in the extreme points.

```python
from scipy import stats

from tail_models import qq_correlation, qq_normal, tail_probability_ratio

rng = np.random.default_rng(0)
samples = {"normal": rng.normal(size=2000), "student t, 3 df": rng.standard_t(3, size=2000),
           "lognormal": rng.lognormal(size=2000)}
print(f"{'sample':<16}{'QQ corr':>9}{'z at 1st':>10}{'z at 50th pct':>15}{'z at max':>10}")
for name, x in samples.items():
    th, z = qq_normal(x)
    print(f"{name:<16}{np.corrcoef(th, z)[0, 1]:9.4f}{z[0]:10.2f}{z[len(z) // 2]:15.2f}{z[-1]:10.2f}")

x = samples["normal"][:50]
(osm, osr), _ = stats.probplot(x)
print("max |our Filliben quantiles - probplot|:", float(np.abs(qq_normal(x, "filliben")[0] - osm).max()))
```

Expected output:

```text
sample            QQ corr  z at 1st  z at 50th pct  z at max
normal             0.9995     -3.87          -0.00      3.09
student t, 3 df    0.9042     -7.39          -0.03     13.87
lognormal          0.7884     -0.81          -0.30     15.71
max |our Filliben quantiles - probplot|: 0.0
```

The t sample (3 degrees of freedom) is "normal in the middle": its centre sits on the line but its extreme z-scores are far larger than a normal sample of 2,000 would produce. The lognormal sample drifts off the line on the whole right side. To draw the plot:

```python
# no-run
import matplotlib.pyplot as plt
th, z = qq_normal(samples["student t, 3 df"])
plt.scatter(th, z, s=4); plt.axline((0, 0), slope=1, color="k")
plt.xlabel("normal quantile"); plt.ylabel("sorted z-score"); plt.show()
```

**Heavy tails.** The normal gives almost no probability to values beyond 4 standard deviations: about 6.3 in 100,000. A t distribution with 3 degrees of freedom has the same shape near the centre but a polynomial tail, so a model that assumes normality will call common extremes "once in a lifetime".

```python
for df in (3, 5, 30):
    print(f"t with {df:>2} df: P(|X| > 4 sd) is {tail_probability_ratio(4.0, df):7.1f} times the normal value")
print("normal P(|Z| > 4):", f"{2 * stats.norm.sf(4):.2e}")
```

Expected output:

```text
t with  3 df: P(|X| > 4 sd) is    97.3 times the normal value
t with  5 df: P(|X| > 4 sd) is    56.4 times the normal value
t with 30 df: P(|X| > 4 sd) is     4.1 times the normal value
normal P(|Z| > 4): 6.33e-05
```

Choose a distribution from how the data arise, not from the best fit on the bulk: counts of independent rare events per interval point to Poisson (this chapter), sums of many small effects to normal, positive multiplicative growth to lognormal, lifetimes to Weibull. A goodness-of-fit test on a few thousand points can hardly tell tails apart, yet tails drive the risk.

### Step 8: how large can a rare rate be?

A component ran for T = 20 hours with no failure. The estimate "0 per hour" is useless, but a *bound* is informative. If failures are a Poisson process with rate λ, the chance of seeing none is e^(−λT). A rate is **rejected** at level α when it would make our data too unlikely, e^(−λT) < α, so every λ above −ln α / T is rejected, and the 1 − α upper confidence bound is

```text
λ_upper = −ln(α) / T          (k = 0 events; at α = 0.05, −ln 0.05 = 2.996, close to 3 / T)
```

"Three over T" is the Poisson cousin of the binomial *rule of three* (see [16.5](../../16-safety-ethics-law/05-alignment/README.md)). With k events the same idea reads: keep every λ with P(X ≤ k | λT) ≥ α. The Poisson tail and the chi-square distribution are linked (the waiting time to the (k+1)-th event is Gamma(k + 1), a rescaled chi-square with 2k + 2 degrees of freedom), which gives the closed form λ_upper = χ²(1 − α; 2k + 2) / (2T). The two-sided exact (Garwood) interval uses χ²(α/2; 2k) / (2T) and χ²(1 − α/2; 2k + 2) / (2T).

```python
from scipy import stats

from tail_models import poisson_rate_interval, poisson_rate_upper, poisson_rates_not_rejected

print("k=0, T=20 h  ->  upper 95% bound:", round(poisson_rate_upper(0, 20.0), 4), "per hour;  3/T =", 3 / 20)
grid = np.linspace(0.0005, 1.0, 20_000)
keep = poisson_rates_not_rejected(2, 20.0, grid)
print(f"k=2, T=20: scan keeps rates up to {keep.max():.4f};  closed form {poisson_rate_upper(2, 20.0):.4f}")
lo, hi = poisson_rate_interval(2, 20.0)
print(f"k=2, T=20: two-sided 95% interval ({lo:.4f}, {hi:.4f}) per hour, point estimate {2 / 20}")

rng = np.random.default_rng(0)
k = rng.poisson(0.5 * 10.0, size=20_000)
print("coverage of the 95% upper bound (true rate 0.5, T=10):", np.mean(0.5 <= stats.chi2.ppf(0.95, 2 * k + 2) / 20.0))
```

Expected output:

```text
k=0, T=20 h  ->  upper 95% bound: 0.1498 per hour;  3/T = 0.15
k=2, T=20: scan keeps rates up to 0.3148;  closed form 0.3148
k=2, T=20: two-sided 95% interval (0.0121, 0.3612) per hour, point estimate 0.1
coverage of the 95% upper bound (true rate 0.5, T=10): 0.9597
```

Coverage is at least the nominal 95%, as it must be for an exact interval on a discrete count: the interval is conservative, never liberal.

## Use it

SciPy has every distribution in the table as an object. The most common bug is a parameter convention, so the checks below also serve as a reference card.

```python
from scipy import stats

from distributions_scratch import beta_pdf, exponential_pdf, gamma_pdf, normal_pdf

checks = {
    "binomial(20, 0.3) pmf at 6": (binomial_pmf(6, 20, 0.3), stats.binom.pmf(6, 20, 0.3)),
    "geometric(0.3) pmf at 3":    (geometric_pmf(3, 0.3), stats.geom.pmf(3, 0.3)),
    "poisson(4) pmf at 7":        (poisson_pmf(7, 4.0), stats.poisson.pmf(7, 4.0)),
    "exponential(rate 2) at 0.4": (exponential_pdf(0.4, 2.0), stats.expon(scale=1 / 2).pdf(0.4)),
    "normal(1, sd 3) pdf at 2":   (normal_pdf(2, 1, 3), stats.norm(loc=1, scale=3).pdf(2)),
    "gamma(k=3, rate 2) at 1.5":  (gamma_pdf(1.5, 3, 2.0), stats.gamma(a=3, scale=1 / 2).pdf(1.5)),
    "beta(2, 5) pdf at 0.3":      (beta_pdf(0.3, 2, 5), stats.beta(2, 5).pdf(0.3)),
}
for name, (ours, ref) in checks.items():
    print(f"{name:<28} ours={ours:.6f}  scipy={ref:.6f}  {'ok' if math.isclose(ours, ref) else 'DIFF'}")

print("gamma(3, rate 2) mean, var:", np.round(stats.gamma(a=3, scale=0.5).stats(moments="mv"), 6),
      " theory:", 3 / 2, 3 / 4)
print("beta(2, 5) mean, var:      ", np.round(stats.beta(2, 5).stats(moments="mv"), 6),
      " theory:", round(2 / 7, 6), round(10 / (49 * 8), 6))
```

Expected output:

```text
binomial(20, 0.3) pmf at 6   ours=0.191639  scipy=0.191639  ok
geometric(0.3) pmf at 3      ours=0.147000  scipy=0.147000  ok
poisson(4) pmf at 7          ours=0.059540  scipy=0.059540  ok
exponential(rate 2) at 0.4   ours=0.898658  scipy=0.898658  ok
normal(1, sd 3) pdf at 2     ours=0.125794  scipy=0.125794  ok
gamma(k=3, rate 2) at 1.5    ours=0.448084  scipy=0.448084  ok
beta(2, 5) pdf at 0.3        ours=2.160900  scipy=2.160900  ok
gamma(3, rate 2) mean, var: [1.5  0.75]  theory: 1.5 0.75
beta(2, 5) mean, var:       [0.285714 0.02551 ]  theory: 0.285714 0.02551
```

Parameter conventions to remember:

| Distribution | SciPy | NumPy `Generator` |
| --- | --- | --- |
| Normal | `stats.norm(loc=μ, scale=σ)` (σ, not σ²) | `rng.normal(μ, σ)` |
| Exponential | `stats.expon(scale=1/λ)` | `rng.exponential(scale=1/λ)` |
| Gamma | `stats.gamma(a=k, scale=1/λ)` | `rng.gamma(k, scale=1/λ)` |
| Geometric | `stats.geom(p)`, support 1, 2, ... | `rng.geometric(p)`, support 1, 2, ... |
| Poisson | `stats.poisson(mu=λ)` | `rng.poisson(λ)` |
| Binomial | `stats.binom(n, p)` | `rng.binomial(n, p)` |

## Common mistakes

- **Passing the variance where the standard deviation is expected.** `stats.norm(0, 4)` has σ = 4, variance 16. NumPy and SciPy both take σ.
- **Rate versus scale.** The exponential and gamma are written with a rate λ in most textbooks and with scale = 1/λ in SciPy and NumPy. A factor of λ² in the variance hides here.
- **Two conventions for the geometric.** "Trials until the first success" (support 1, 2, ..., mean 1/p) and "failures before the first success" (support 0, 1, ..., mean (1 − p)/p) are both called geometric. SciPy's `geom` is the first; `stats.nbinom(1, p)` is the second.
- **Using a normal model for counts or positive quantities.** A normal fitted to small counts puts probability on negative values. Check the support first, then the mean–variance relationship: Poisson needs variance ≈ mean.
- **Overflow in PMFs.** Computing λᵏ / k! or C(n, k) pᵏ directly fails for large k or n. Work with logarithms (`math.lgamma`, `scipy.special.gammaln`) or call the library's `logpmf`.

## Summary

- Bernoulli → binomial (count successes, mean np, variance np(1 − p)) → Poisson (rare events, mean = variance = λ) → exponential (gaps, mean 1/λ, memoryless) → gamma (sum of k gaps).
- Binomial(n, λ/n) → Poisson(λ) as n → ∞, because (1 − λ/n)ⁿ → e^(−λ).
- The normal is fixed by μ and σ²; z = (x − μ)/σ; 68.3/95.4/99.7% within 1/2/3 σ and 95% within ±1.96σ.
- Box–Muller: sqrt(−2 ln U1)·(cos 2πU2, sin 2πU2) gives two independent N(0, 1) samples.
- Beta lives on (0, 1) and is the usual prior for a probability; check SciPy's loc/scale conventions every time.
- Weibull(β, η) has hazard (β/η)(t/η)^(β−1): rising for β > 1, constant for β = 1 (exponential), falling for β < 1; 63.2% fail by age η.
- A QQ plot plots sorted z-scores against normal quantiles; an S-shape means heavy tails, a bow means skew. Z-scoring does not make data normal.
- Beyond 4 standard deviations a t₃ model puts about 100 times the probability of a normal; pick the family from how the data arise.
- With zero events in exposure T, the 95% upper bound on a Poisson rate is −ln(0.05)/T ≈ 3/T; with k events use χ²(0.95; 2k + 2)/(2T).

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Box, G. E. P., Muller, M. E. (1958). A note on the generation of random normal deviates. *Annals of Mathematical Statistics*, 29(2), 610–611. https://doi.org/10.1214/aoms/1177706645
- Stigler, S. M. (1986). *The History of Statistics: The Measurement of Uncertainty before 1900*. Harvard University Press. (de Moivre, Gauss, Poisson.)
- Bortkiewicz, L. von (1898). *Das Gesetz der kleinen Zahlen*. Teubner, Leipzig.
- Le Cam, L. (1960). An approximation theorem for the Poisson binomial distribution. *Pacific Journal of Mathematics*, 10(4), 1181–1197. https://doi.org/10.2140/pjm.1960.10.1181
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Sections 6.5 "Gaussian Distribution" and 6.6 "Conjugacy and the Exponential Family". https://mml-book.com
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists*. O'Reilly. Chapter 2, sections "Normal Distribution" through "Poisson and Related Distributions".
- SciPy documentation: continuous and discrete distributions in `scipy.stats`. https://docs.scipy.org/doc/scipy/reference/stats.html
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 2, sections "Standard Normal and QQ-Plots", "Long-Tailed Distributions", "Weibull Distribution" and "Estimating the Failure Rate".
- Garwood, F. (1936). Fiducial limits for the Poisson distribution. *Biometrika*, 28(3/4), 437–442. https://doi.org/10.2307/2333958
- Weibull, W. (1951). A statistical distribution function of wide applicability. *Journal of Applied Mechanics*, 18, 293–297.
