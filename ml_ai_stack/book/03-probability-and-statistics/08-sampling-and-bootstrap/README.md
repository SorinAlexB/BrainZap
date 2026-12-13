# 3.8 Sampling distributions and the bootstrap

> Track: **Core** · Time: ~80 min · Prerequisites: [3.7 Law of large numbers and the central limit theorem](../07-lln-and-clt/README.md), [3.3 Random variables and distributions](../03-random-variables/README.md)
>
> You will be able to: explain what a sampling distribution and a standard error are, tell a standard deviation from a standard error, recognise sampling bias, and compute bootstrap standard errors and percentile, basic and BCa confidence intervals from scratch that match `scipy.stats.bootstrap` exactly.

**Origin.** Bradley Efron introduced the bootstrap in 1979, as a computer-age generalisation of the older jackknife of Quenouille and Tukey ([Efron 1979](#references)). The name comes from the phrase "to pull oneself up by one's bootstraps": the sample is used to learn about the variability of statistics computed from that same sample. Efron's bias-corrected and accelerated (BCa) interval followed in 1987.

## Why this matters

You evaluate a model on 500 test examples and get an F1 score of 0.81. A colleague's model gets 0.79. Is yours better, or is the difference noise? There is no textbook formula for the standard error of F1, or of a median, an AUC, a ratio of two means, or a fitted model coefficient under messy conditions. The bootstrap gives one for any statistic you can compute, with a few lines of code and no distributional assumptions. It is also the "bagging" in random forests (chapter [6.11](../../06-classical-ml/11-random-forests/README.md)). And the ideas underneath (sampling distributions, standard errors, bias) are what make confidence intervals and tests in the following chapters make sense.

## Intuition

Imagine you could survey a fresh random sample of 100 people every day and compute their median income. The daily medians would vary. Their histogram is the *sampling distribution* of the median, and its standard deviation, the *standard error*, tells you how far one day's median typically is from the true one.

In reality you get one sample. The bootstrap's trick: **treat the sample as if it were the population**. Draw a new "sample" of 100 from your 100 people *with replacement* (some people appear twice, some not at all), compute its median, and repeat thousands of times. The spread of those medians approximates the spread you would have seen across real repeated surveys.

```mermaid
flowchart LR
    P["Population (unknown)"] -->|"sample n"| S["Your sample"]
    S -->|"statistic"| T["theta-hat"]
    S -->|"resample n with replacement, B times"| R["B bootstrap samples"]
    R -->|"statistic on each"| D["Bootstrap distribution of theta-hat*"]
    D -->|"spread and quantiles"| CI["Standard error and confidence interval"]
```

## The idea, precisely

**Population, parameter, sample, statistic.** The *population* is the full set (or distribution) you care about; a *parameter* θ is a number describing it, such as its mean or median. A *sample* x1, ..., xn is the data you observe; a *statistic* θ̂ = s(x1, ..., xn) is any number computed from it. Because the sample is random, θ̂ is a random variable. Its distribution over repeated samples is the **sampling distribution**, and its standard deviation is the **standard error** SE(θ̂).

**Standard deviation versus standard error.** The standard deviation σ describes how spread out *individual observations* are. The standard error describes how spread out *a statistic* is across samples. For the mean of n independent draws, SE(x̄) = σ/√n ([3.7](../07-lln-and-clt/README.md)). More data shrinks the standard error but not the standard deviation.

**Sampling without replacement.** Drawing n items from a finite population of N without replacement makes the draws slightly negatively dependent, and

```text
SE(x̄) = (σ/√n) · sqrt((N − n)/(N − 1))
```

The second factor, the *finite population correction*, is close to 1 when n is a small fraction of N, which is why the "infinite population" formula is used almost everywhere.

**Sampling bias.** All of this assumes the sample is *random*. If the way you collect data favours some units, the sampling distribution is centred on the wrong value, and a bigger sample only makes you more confident in the wrong answer. The classic example is the *Literary Digest* poll of 1936, which mailed millions of ballots drawn largely from telephone directories and car registrations, received about 2.4 million replies (only about a quarter of the roughly 10 million ballots mailed, and Roosevelt's opponents were more likely to reply, a *non-response bias*), and predicted a landslide defeat for Franklin Roosevelt, who then won 46 of 48 states. Models trained on logged data, such as users who clicked or loans that were approved, face the same problem. The bootstrap cannot detect or fix bias of this kind; it only measures sampling noise.

**The bootstrap principle.** The population distribution F is unknown, but the *empirical distribution* F̂n, which puts probability 1/n on each observed point, approximates it (Glivenko–Cantelli, [3.3](../03-random-variables/README.md)). Sampling n points from F̂n is exactly sampling n points from the data with replacement. So:

1. Draw B *bootstrap samples* x*₁, ..., x*_B, each of n points chosen from the data with replacement.
2. Compute the statistic on each: θ̂*_b = s(x*_b).
3. Use the distribution of the θ̂*_b as a stand-in for the sampling distribution of θ̂. The bootstrap principle is that the relationship of θ̂* to θ̂ mimics the relationship of θ̂ to θ.

The **bootstrap standard error** is the standard deviation of the θ̂*_b. A bootstrap sample contains on average a fraction 1 − (1 − 1/n)ⁿ ≈ 1 − 1/e ≈ 63.2% of the distinct original points; the rest are repeats.

**Bootstrap confidence intervals.** Let q_α be the α-quantile of the θ̂*_b and α = 0.05 for a 95% interval.

| Method | Interval | Idea |
| --- | --- | --- |
| Normal | θ̂ ± 1.96 · SE_boot | assumes θ̂ is roughly normal |
| Percentile | [q_{α/2}, q_{1−α/2}] | read the middle 95% of the bootstrap distribution |
| Basic (reverse percentile) | [2θ̂ − q_{1−α/2}, 2θ̂ − q_{α/2}] | the error θ̂* − θ̂ mimics θ̂ − θ, so flip it |
| BCa | [q_{α1}, q_{α2}] with adjusted levels | percentile corrected for bias and skew |

For BCa ([Efron 1987](#references)), the *bias correction* z0 = Φ⁻¹(fraction of θ̂* below θ̂, ties counted as one half, as SciPy does) measures whether the bootstrap distribution is centred off θ̂, and the *acceleration* a, estimated from the jackknife values θ̂₍ᵢ₎ (the statistic with point i left out) as

```text
a = Σ (θ̄ − θ̂₍ᵢ₎)³ / (6 · [Σ (θ̄ − θ̂₍ᵢ₎)²]^(3/2)),     θ̄ = mean of the θ̂₍ᵢ₎
```

measures how the standard error changes with the parameter (skewness). The adjusted levels are α1 = Φ(z0 + (z0 + z_{α/2})/(1 − a(z0 + z_{α/2}))) and α2 likewise with z_{1−α/2}. When z0 = a = 0, BCa is the percentile interval. BCa is the default in `scipy.stats.bootstrap`.

**How many resamples?** B of a few hundred gives a usable standard error; percentile and BCa intervals use the tails, so use B = 2,000 to 10,000. More resamples remove Monte Carlo noise from the bootstrap itself; they never add information about the population.

**When the bootstrap fails.** It needs F̂n to be a good stand-in for F *as far as the statistic is concerned*. It fails for statistics that depend on extremes (the sample maximum), works poorly for very small n (the data simply does not show the tails), and gives standard errors that are too small for dependent data such as time series (use a block bootstrap, which resamples contiguous chunks). For the theory, see [Efron and Tibshirani (1993)](#references).

## Build it

The functions live in [`src/bootstrap_scratch.py`](src/bootstrap_scratch.py). Each statistic is a function `stat(x, axis)`, like `np.mean` or `np.median`, so a batch of resamples is evaluated in one call.

### Step 1: a population and its sampling distributions

A synthetic population of 100,000 incomes with a long right tail (log-normal). In a real problem you never see the population; here we do, so we can check the bootstrap against the truth.

```python
import math

import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
population = np.round(rng.lognormal(mean=10.8, sigma=0.6, size=100_000), -1)
print(f"population mean {population.mean():,.0f}, median {np.median(population):,.0f}, "
      f"sd {population.std():,.0f}")


def sampling_distribution(population, stat, n, reps, seed=0):
    """stat on `reps` fresh samples of size n, drawn without replacement."""
    rng = np.random.default_rng(seed)
    idx = np.array([rng.choice(population.size, n, replace=False) for _ in range(reps)])
    return stat(population[idx], axis=1)


sigma = population.std()
for n in [25, 100, 400]:
    means = sampling_distribution(population, np.mean, n, 2_000, seed=n)
    medians = sampling_distribution(population, np.median, n, 2_000, seed=n + 1)
    print(f"n={n:>3}  SE(mean): simulated {means.std():>6,.0f}  sigma/sqrt(n) {sigma / math.sqrt(n):>6,.0f}"
          f"   SE(median): simulated {medians.std():>6,.0f}")
```

Expected output:

```text
population mean 58,658, median 48,900, sd 38,709
n= 25  SE(mean): simulated  7,821  sigma/sqrt(n)  7,742   SE(median): simulated  7,716
n=100  SE(mean): simulated  3,892  sigma/sqrt(n)  3,871   SE(median): simulated  3,628
n=400  SE(mean): simulated  1,919  sigma/sqrt(n)  1,935   SE(median): simulated  1,856
```

The standard error of the mean matches σ/√n and halves each time n quadruples. The median has no such simple formula, but the simulation shows the same 1/√n behaviour, and on this skewed population the median is slightly more stable than the mean. The standard deviation of incomes stays about 39,000 whatever n is: individuals do not become less variable because you sampled more of them.

### Step 2: the finite population correction

Sample half the population without replacement, and the mean barely varies: 50% of the population is already in every sample.

```python
N, n = population.size, 50_000
fpc = math.sqrt((N - n) / (N - 1))
means_half = sampling_distribution(population, np.mean, n, 200, seed=5)
print(f"simulated SE {means_half.std():.1f}   sigma/sqrt(n) {sigma / math.sqrt(n):.1f}   "
      f"with correction {sigma / math.sqrt(n) * fpc:.1f}   (factor {fpc:.4f})")
```

Expected output:

```text
simulated SE 123.6   sigma/sqrt(n) 173.1   with correction 122.4   (factor 0.7071)
```

### Step 3: the bootstrap from a single sample

Now the realistic situation: one sample of n = 100 and nothing else.

```python
def bootstrap_distribution(data, stat, n_resamples=9999, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, data.size, (n_resamples, data.size))   # B rows of n indices
    return stat(data[idx], axis=-1)


sample = population[np.random.default_rng(42).choice(population.size, 100, replace=False)]
true_se_mean = sampling_distribution(population, np.mean, 100, 2_000, seed=100).std()
true_se_median = sampling_distribution(population, np.median, 100, 2_000, seed=101).std()

boot_mean = bootstrap_distribution(sample, np.mean, 9999, seed=1)
boot_median = bootstrap_distribution(sample, np.median, 9999, seed=2)
print(f"sample mean {sample.mean():,.0f}  bootstrap SE {boot_mean.std(ddof=1):,.0f}  "
      f"formula s/sqrt(n) {sample.std(ddof=1) / 10:,.0f}  true SE {true_se_mean:,.0f}")
print(f"sample median {np.median(sample):,.0f}  bootstrap SE {boot_median.std(ddof=1):,.0f}  "
      f"true SE {true_se_median:,.0f}")

idx = np.random.default_rng(3).integers(0, 100, (5_000, 100))
unique_share = np.mean([np.unique(row).size / 100 for row in idx])
print(f"average share of distinct points in a resample: {unique_share:.4f}   "
      f"theory 1 - (1 - 1/n)^n = {1 - 0.99 ** 100:.4f}")
```

Expected output:

```text
sample mean 58,473  bootstrap SE 3,868  formula s/sqrt(n) 3,856  true SE 3,892
sample median 45,650  bootstrap SE 3,765  true SE 3,628
average share of distinct points in a resample: 0.6337   theory 1 - (1 - 1/n)^n = 0.6340
```

From one sample of 100, the bootstrap recovers the standard error of the mean about as well as the formula does, and estimates the standard error of the median, for which there is no simple formula, to within the accuracy you can expect from 100 observations. Neither estimate is exact: both are computed from this one sample.

### Step 4: four confidence intervals for the median

```python
from scipy.special import ndtr, ndtri


def ci_percentile(boot, level=0.95):
    a = (1 - level) / 2
    return tuple(np.quantile(boot, [a, 1 - a]))


def ci_basic(boot, theta_hat, level=0.95):
    lo, hi = ci_percentile(boot, level)
    return 2 * theta_hat - hi, 2 * theta_hat - lo


def ci_normal(boot, theta_hat, level=0.95):
    z = ndtri(1 - (1 - level) / 2)
    se = boot.std(ddof=1)
    return theta_hat - z * se, theta_hat + z * se


def jackknife(data, stat):
    n = data.size
    keep = ~np.eye(n, dtype=bool)                      # row i leaves out point i
    return stat(np.broadcast_to(data, (n, n))[keep].reshape(n, n - 1), axis=-1)


def ci_bca(data, stat, boot, level=0.95):
    theta_hat = stat(data, axis=-1)
    share = (np.count_nonzero(boot < theta_hat) + np.count_nonzero(boot <= theta_hat)) / (2 * boot.size)
    z0 = ndtri(share)                                  # bias correction
    jk = jackknife(data, stat)
    d = jk.mean() - jk
    acc = (d ** 3).sum() / (6 * (d ** 2).sum() ** 1.5)  # acceleration
    alpha = (1 - level) / 2
    levels = [ndtr(z0 + (z0 + z) / (1 - acc * (z0 + z))) for z in (ndtri(alpha), ndtri(1 - alpha))]
    return tuple(np.quantile(boot, levels)), z0, acc


med = np.median(sample)
(bca_lo, bca_hi), z0, acc = ci_bca(sample, np.median, boot_median)
print(f"median {med:,.0f}   true population median {np.median(population):,.0f}")
for name, (lo, hi) in [("normal", ci_normal(boot_median, med)), ("percentile", ci_percentile(boot_median)),
                       ("basic", ci_basic(boot_median, med)), ("BCa", (bca_lo, bca_hi))]:
    print(f"{name:>10}: [{lo:>8,.0f}, {hi:>8,.0f}]")
print(f"BCa ingredients: z0 = {z0:.4f}, acceleration = {acc:.4f}")
```

Expected output:

```text
median 45,650   true population median 48,900
    normal: [  38,271,   53,029]
percentile: [  39,800,   56,390]
     basic: [  34,910,   51,500]
       BCa: [  39,671,   56,380]
BCa ingredients: z0 = -0.0229, acceleration = 0.0000
```

The four intervals agree roughly but not exactly, and all contain the true median. The acceleration is exactly 0 here, for a reason worth knowing: leaving one of 100 points out moves the median to one of only two values (the 50th or 51st order statistic), 50 times each, so the jackknife sees no skew at all. For the median, BCa therefore reduces to a bias-corrected percentile interval. The methods differ most when the bootstrap distribution is skewed, which is where the choice matters.

### Step 5: do the intervals keep their promise?

Coverage is the only honest test of an interval method: simulate many experiments from a known distribution and count how often the interval contains the truth. Here the data are exponential (skewed) with true mean 1 and n = 20.

```python
from bootstrap_scratch import coverage

expo = lambda r, n: r.exponential(1.0, n)
for method in ["normal", "percentile", "basic", "bca"]:
    cov = coverage(expo, 1.0, np.mean, n=20, method=method, experiments=2_000, n_resamples=1_000, seed=7)
    print(f"{method:>10}: {cov:.3f}")
```

Expected output:

```text
    normal: 0.893
percentile: 0.897
     basic: 0.881
       bca: 0.910
```

All of them fall short of 95% with only 20 skewed observations (the standard error of each coverage estimate is about 0.007). The bootstrap cannot see tail behaviour that 20 points do not show. BCa, which corrects for skew, comes closest; the basic interval, which reflects the bootstrap distribution and so puts its long tail on the wrong side, does worst. Exercise 4 repeats the experiment with n = 200.

### Step 6: where the bootstrap breaks

The sample maximum, used to estimate the upper end θ = 1 of a Uniform(0, θ) distribution. Every bootstrap maximum is at most the sample maximum, which is below 1, so no percentile interval can ever contain the truth.

```python
u = np.random.default_rng(8).random(50)
boot_max = bootstrap_distribution(u, np.max, 9999, seed=9)
print(f"sample max {u.max():.4f}; share of resamples whose max equals it: {np.mean(boot_max == u.max()):.4f}"
      f"   theory 1 - (1 - 1/n)^n = {1 - (1 - 1 / 50) ** 50:.4f}")
lo, hi = ci_percentile(boot_max)
print(f"percentile interval: ({lo:.4f}, {hi:.4f})   true value 1.0")
```

Expected output:

```text
sample max 0.9888; share of resamples whose max equals it: 0.6417   theory 1 - (1 - 1/n)^n = 0.6358
percentile interval: (0.9114, 0.9888)   true value 1.0
```

The bootstrap distribution of the maximum is a spike: about 64% of resamples contain the largest point, and no resample can exceed it. The true sampling distribution of the maximum of 50 uniforms is continuous, with P(max ≤ t) = t⁵⁰, and its typical gap below 1 is about 1/50. The bootstrap needs statistics that are smooth functions of the data; extremes are not.



### Step 7: sampling designs, stratification, and bias against size

Everything above assumed a simple random sample. In practice the first question is who could have been sampled at all. The **sampling frame** is the list you actually draw from (the customer table, the log of today's requests); the **accessible population** is whoever is on it. A frame that omits people, such as customers who churned last month, or a stream that you only sample on weekdays, silently redefines the population. Decide what "a customer" means, and when, before sampling.

A **simple random sample** gives every unit the same chance. A **stratified sample** first splits the population into groups (strata) that differ in the quantity of interest, say light and heavy users, and samples inside each. With population shares W_h = N_h/N, stratum means x̄_h, sizes n_h and variances s_h², the estimator and its variance are

```text
x̄_st = Σ_h W_h x̄_h              Var(x̄_st) = Σ_h W_h² s_h² / n_h
```

*Proportional allocation* sets n_h = n W_h, and then the variance equals the within-stratum part of the variance only: the between-strata spread no longer adds noise. *Disproportionate allocation* deliberately over-samples a small stratum, for example to measure heavy users precisely. The sample is then no longer representative, so a plain mean is biased toward the over-sampled group; weighting each stratum by W_h (equivalently, each row by the design weight N_h/n_h) removes the bias. scikit-learn's `train_test_split(stratify=...)` applies the same idea to keep class shares equal in both parts ([6.7](../../06-classical-ml/07-cross-validation-and-tuning/README.md)).

```python
import pandas as pd

from sampling_design import (simple_random_sample, stratified_mean, stratified_sample,
                             stratified_variance, stratum_shares)

rng_d = np.random.default_rng(7)
users = pd.concat([pd.DataFrame({"stratum": "light", "y": rng_d.normal(10, 8, 9000)}),
                   pd.DataFrame({"stratum": "heavy", "y": rng_d.normal(60, 8, 1000)})]).reset_index(drop=True)
shares = stratum_shares(users, "stratum")
truth = users["y"].mean()

def repeat(fn, reps=400):
    return np.array([fn(i) for i in range(reps)])

srs_est = repeat(lambda i: simple_random_sample(users, 50, seed=i)["y"].mean())
prop_est = repeat(lambda i: stratified_mean(stratified_sample(users, "stratum", {"light": 45, "heavy": 5}, seed=i), shares))
over_plain = repeat(lambda i: stratified_sample(users, "stratum", {"light": 25, "heavy": 25}, seed=i)["y"].mean())
over_weighted = repeat(lambda i: stratified_mean(stratified_sample(users, "stratum", {"light": 25, "heavy": 25}, seed=i), shares))

print(f"population mean {truth:.2f}; shares {shares}")
print(f"simple random, n=50:           mean of estimates {srs_est.mean():6.2f}, SE {srs_est.std():.2f}")
print(f"stratified proportional, n=50: mean of estimates {prop_est.mean():6.2f}, SE {prop_est.std():.2f}")
print(f"25+25 over-sample, plain mean: mean of estimates {over_plain.mean():6.2f}  (biased)")
print(f"25+25 over-sample, weighted:   mean of estimates {over_weighted.mean():6.2f}, SE {over_weighted.std():.2f}")
one = stratified_sample(users, "stratum", {"light": 45, "heavy": 5}, seed=0)
print(f"variance formula on one sample: SE {stratified_variance(one, shares) ** 0.5:.2f}")
```

Expected output:

```text
population mean 14.90; shares {'heavy': 0.1, 'light': 0.9}
simple random, n=50:           mean of estimates  15.12, SE 2.46
stratified proportional, n=50: mean of estimates  14.93, SE 1.11
25+25 over-sample, plain mean: mean of estimates  35.05  (biased)
25+25 over-sample, weighted:   mean of estimates  14.89, SE 1.38
variance formula on one sample: SE 1.12
```

Here the strata differ a lot (means 10 and 60), so stratifying cuts the standard error to under half of the simple random sample's. The weighted over-sample is unbiased again but noisier than proportional allocation, the price paid for a larger look at the heavy users.

Two more design facts matter.

**Self-selection.** People who write reviews, answer surveys or click "rate this" are not a random sample: they feel strongly. The average review score of a product is therefore a poor estimate of the average customer experience. Comparing two similar products whose reviewers are selected in the same way can still be informative, since the bias is shared and cancels in the difference, but only to the extent that the two selections really are alike.

**Size versus quality.** A huge sample does not repair a biased one: its standard error shrinks, so it becomes confidently wrong. Where size does matter is the long tail. If you need many separate small groups, or events that are individually rare (rare search queries, rare diseases), a modest sample sees most of them zero or one time.

```python
rng_q = np.random.default_rng(11)
true_mean = 5.0
convenience = rng_q.normal(true_mean + 1.0, 2.0, 1_000_000)      # a big sample from a biased channel
careful = rng_q.normal(true_mean, 2.0, 400)                       # a small random sample
print(f"1,000,000 biased: {convenience.mean():.3f} +/- {convenience.std() / np.sqrt(convenience.size):.3f}")
print(f"      400 random: {careful.mean():.3f} +/- {careful.std(ddof=1) / np.sqrt(careful.size):.3f}   (truth {true_mean})")

queries = rng_q.zipf(1.3, 2_000_000)           # a long-tailed query log: a few very common, many rare
for n_q in (10_000, 100_000, 1_000_000):
    seen = queries[:n_q]
    values, counts = np.unique(seen, return_counts=True)
    print(f"sample of {n_q:>9,}: {values.size:>6,} distinct queries seen, {np.mean(counts == 1):.0%} of them only once")
```

Expected output:

```text
1,000,000 biased: 6.000 +/- 0.002
      400 random: 5.076 +/- 0.103   (truth 5.0)
sample of    10,000:  1,665 distinct queries seen, 78% of them only once
sample of   100,000:  9,739 distinct queries seen, 77% of them only once
sample of 1,000,000: 56,700 distinct queries seen, 77% of them only once
```

The million-row sample is precise and wrong; the 400-row one is noisy and right. For the query log the opposite holds: distinct queries keep appearing as n grows, so a few thousand rows cannot describe the tail. Ask what the estimate needs: a clean, representative, modest sample for a population mean; a very large one for the long tail.

## Use it

`scipy.stats.bootstrap` does all of this. It draws its resamples with one call `rng.integers(0, n, (n_resamples, n))`, the same as our function, so with the same seed the results agree to the last digit.

```python
from bootstrap_scratch import ci_bca as bca_scratch

for method in ["percentile", "basic", "BCa"]:
    res = stats.bootstrap((sample,), np.median, n_resamples=9999, method=method,
                          rng=np.random.default_rng(2))
    lo, hi = res.confidence_interval
    print(f"scipy {method:>10}: [{lo:,.0f}, {hi:,.0f}]  SE {res.standard_error:,.0f}")
print("same bootstrap distribution:", np.array_equal(res.bootstrap_distribution, boot_median))
print("our BCa equals scipy's:", np.allclose(bca_scratch(sample, np.median, boot_median), res.confidence_interval))

# Paired data: resample rows, keeping (x, y) together, here for a correlation.
from sklearn.datasets import load_iris

iris = load_iris().data
x, y = iris[:, 0], iris[:, 1]                      # sepal length and width
corr = lambda a, b, axis=-1: np.array([np.corrcoef(ai, bi)[0, 1] for ai, bi in zip(np.atleast_2d(a), np.atleast_2d(b))]).squeeze()
res = stats.bootstrap((x, y), corr, paired=True, vectorized=True, n_resamples=2000,
                      method="percentile", rng=np.random.default_rng(4))
rows = np.random.default_rng(4).integers(0, x.size, (2000, x.size))
ours = corr(x[rows], y[rows])
print(f"correlation {np.corrcoef(x, y)[0, 1]:.4f}, scipy 95% CI "
      f"[{res.confidence_interval.low:.4f}, {res.confidence_interval.high:.4f}], "
      f"ours [{np.quantile(ours, 0.025):.4f}, {np.quantile(ours, 0.975):.4f}]")
```

Expected output:

```text
scipy percentile: [39,800, 56,390]  SE 3,765
scipy      basic: [34,910, 51,500]  SE 3,765
scipy        BCa: [39,671, 56,380]  SE 3,765
same bootstrap distribution: True
our BCa equals scipy's: True
correlation -0.1176, scipy 95% CI [-0.2645, 0.0215], ours [-0.2645, 0.0215]
```

For paired data, such as two columns of the same rows or a model's predictions and labels on the same test examples, resample *rows*, not each column on its own. Resampling columns independently would destroy exactly the relationship you are measuring.

## Common mistakes

- **Confusing standard deviation with standard error.** "Income sd 38,000" describes people; "SE of the mean 3,800 with n = 100" describes the estimate. Error bars on a bar chart of means should be standard errors or confidence intervals, and you should say which.
- **Believing the bootstrap creates information.** It resamples the data you have. With n = 10 it cannot reveal a tail that 10 points do not show, and it does nothing about a biased sample.
- **Resampling the wrong unit.** If one user contributes many rows, resample users, not rows; for time series, resample blocks. Treating dependent rows as independent gives standard errors that are too small.
- **Using the bootstrap for extremes.** Maximum, minimum and other statistics determined by a few points are not bootstrappable in the plain form; the intervals do not cover.
- **Too few resamples for an interval.** B = 100 is enough for a rough standard error but not for 2.5% and 97.5% quantiles; use thousands, and fix the seed so the reported interval can be reproduced.

## Summary

- A statistic varies from sample to sample; its distribution is the sampling distribution and its standard deviation is the standard error. For the mean, SE = σ/√n (times sqrt((N − n)/(N − 1)) without replacement from a finite population).
- Sampling bias shifts the sampling distribution; more data does not fix it, and neither does the bootstrap.
- Bootstrap: resample n points with replacement B times, recompute the statistic; the spread of the results estimates the SE of any statistic. Each resample holds about 63.2% of the distinct points.
- Intervals: normal (θ̂ ± 1.96·SE), percentile (middle quantiles), basic (reflected), BCa (bias- and skew-corrected, SciPy's default). Check coverage when n is small or the data are skewed.
- The bootstrap fails for extremes such as the maximum, needs resampling of independent units, and matches `scipy.stats.bootstrap` exactly when the resampling is the same.
- Define the frame and the accessible population first. Stratified sampling estimates x̄_st = Σ W_h x̄_h with variance Σ W_h² s_h²/n_h; if you over-sample a stratum, weight by W_h. Self-selected samples are biased; more rows do not fix bias, but long-tail problems do need very large samples.

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics*, 7(1), 1–26. https://doi.org/10.1214/aos/1176344552
- Efron, B. (1987). Better bootstrap confidence intervals. *Journal of the American Statistical Association*, 82(397), 171–185. https://doi.org/10.1080/01621459.1987.10478410
- Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC. Chapters 6 (standard errors), 13–14 (percentile and BCa intervals).
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists*. O'Reilly. Chapter 2, "Data and Sampling Distributions": random sampling and sample bias, sampling distribution of a statistic, standard error, the bootstrap, confidence intervals.
- Squire, P. (1988). Why the 1936 Literary Digest poll failed. *Public Opinion Quarterly*, 52(1), 125–133. https://doi.org/10.1086/269085
- SciPy documentation: `scipy.stats.bootstrap`. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 2, sections "Random Sampling and Sample Bias", "Selection Bias" and "Size versus Quality: When Does Size Matter?".
- Lohr, S. L. (2021). *Sampling: Design and Analysis* (3rd ed.). CRC Press. (Stratified sampling, allocation and weighting.)
