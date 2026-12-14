# 3.10 Confidence intervals

> Track: **Core** · Time: ~70 min · Prerequisites: [3.7 Law of large numbers and the central limit theorem](../07-lln-and-clt/README.md), [3.8 Sampling distributions and the bootstrap](../08-sampling-and-bootstrap/README.md), [3.9 Estimation: MLE and MAP](../09-mle-and-map/README.md)
>
> You will be able to: build z, t, proportion and bootstrap confidence intervals, state correctly what "95% confidence" means, and check any interval method's real coverage by simulation.

**Origin.** Jerzy Neyman set out the theory of confidence intervals, including the name and the coverage interpretation used here, in 1937 ([Neyman 1937](#references)). The t distribution behind the most common interval was published by William Sealy Gosset under the pen name "Student" in 1908 ([Student 1908](#references)).

## Why this matters

Your new model scores 87% accuracy on a 200-example test set; the old one scored 85%. Is the new one better? A single number cannot say, because a different 200 examples would give a different score. A confidence interval puts a range around the estimate that reflects how much it would move under resampling. Without it you will ship changes that are noise, and report results that do not replicate.

## Intuition

Think of a ring toss at a fair. The peg is the true value (say, the true mean delivery time μ). You cannot see the peg; you can only throw rings. Each experiment is one throw: you collect data and draw a ring (an interval) around your estimate. A "95% method" is a way of throwing rings that lands on the peg in 95% of throws.

After one throw the ring either surrounds the peg or it does not. You do not know which. The 95% describes the throwing method, not this particular ring. That is the whole interpretation, and we will verify it by throwing thousands of rings in code.

Two things make a ring narrower: more data (each ring is built from a more precise estimate) and less confidence (a 90% ring is smaller than a 99% ring, and misses more often).

## The idea, precisely

**Definition.** Let the data X come from a distribution with unknown parameter θ. A **1 − α confidence interval** is a pair of statistics L(X), U(X), computed from the data alone, such that

```text
P( L(X) ≤ θ ≤ U(X) ) = 1 − α       for every possible value of θ
```

(or at least 1 − α, for conservative methods). The probability is over the random data X. θ is fixed. The number 1 − α is the **confidence level**, and the actual long-run fraction of intervals that contain θ is the **coverage**. A method is correct when its coverage equals its stated level.

**The correct reading.** "We computed the 95% interval [4.1, 5.3]" means: this interval came from a procedure that captures the true value in 95% of repeated experiments. It does *not* mean "there is a 95% probability that θ lies in [4.1, 5.3]". In the frequentist framework θ is not random, so that probability is either 0 or 1. A statement of the second kind needs a prior and is a Bayesian credible interval ([3.13](../13-bayesian-inference/README.md)).

**Building one from a pivot.** A pivot is a function of data and parameter whose distribution does not depend on the parameter. For n i.i.d. draws from N(μ, σ²) with σ known, the sample mean x̄ has standard deviation σ/√n (its **standard error**), and

```text
Z = (x̄ − μ) / (σ/√n)  ~  N(0, 1)
P(−1.96 ≤ Z ≤ 1.96) = 0.95
rearrange for μ:   P( x̄ − 1.96·σ/√n  ≤  μ  ≤  x̄ + 1.96·σ/√n ) = 0.95
```

So the **z-interval** is x̄ ± z·σ/√n, where z = z₁₋α/₂ is the standard normal quantile (1.96 for 95%, 1.645 for 90%, 2.576 for 99%). By the central limit theorem ([3.7](../07-lln-and-clt/README.md)) the same interval is approximately right for non-normal data once n is large enough.

**The t-interval.** σ is almost never known. Replace it with the sample standard deviation s (divide by n − 1). The pivot T = (x̄ − μ)/(s/√n) no longer follows N(0, 1): s is itself noisy, which fattens the tails. For normal data T follows Student's t distribution with n − 1 **degrees of freedom**, so

```text
x̄ ± t₁₋α/₂, n−1 · s/√n
```

For n = 5, t₀.₉₇₅,₄ = 2.776 instead of 1.96; by n = 30 it is 2.045; as n grows it approaches 1.96.

**Proportions.** For k successes in n trials, p̂ = k/n has standard error √(p(1 − p)/n). Plugging in p̂ gives the **Wald interval** p̂ ± z√(p̂(1 − p̂)/n). It is in every introductory book and it is bad for small n or p near 0 or 1: with k = 0 it has width zero. The **Wilson score interval** ([Wilson 1927](#references)) inverts the test instead of plugging in, which gives

```text
centre = (p̂ + z²/(2n)) / (1 + z²/n)
half   = z · √( p̂(1 − p̂)/n + z²/(4n²) ) / (1 + z²/n)
```

Its centre is pulled toward 1/2, and its coverage stays close to the nominal level even for small n. Brown, Cai and DasGupta's review recommends Wilson (among a few alternatives) over Wald for these reasons ([Brown et al. 2001](#references)).

**Bootstrap percentile interval.** When there is no formula (a median, a ratio, an AUC), resample the data with replacement many times, compute the statistic each time, and take the middle 95% of those values ([3.8](../08-sampling-and-bootstrap/README.md)).

**Width scales as 1/√n.** Every interval above has half-width proportional to 1/√n. To halve the width you need four times the data.

## Build it

The functions live in [`src/confidence_intervals.py`](src/confidence_intervals.py).

### Step 1: one interval

Twenty delivery times in minutes, drawn from a distribution whose true mean we happen to know is 50:

```python
import numpy as np
from confidence_intervals import t_interval, z_critical, z_interval

rng = np.random.default_rng(0)
x = rng.normal(loc=50, scale=10, size=20)
print(f"mean = {x.mean():.2f}, s = {x.std(ddof=1):.2f}")
print(f"z critical for 95%: {z_critical(0.95):.4f}")
print("z-interval (sigma=10 known):", np.round(z_interval(x, sigma=10), 2))
print("t-interval (sigma unknown): ", np.round(t_interval(x), 2))
```

Expected output:

```text
mean = 48.17, s = 8.73
z critical for 95%: 1.9600
z-interval (sigma=10 known): [43.79 52.55]
t-interval (sigma unknown):  [44.08 52.25]
```

Both contain 50 this time. The t-interval is narrower here only because this sample's s (8.73) happens to be below the true σ (10); on average it is wider.

### Step 2: throw a hundred rings

```python
mu, n = 50, 20
misses = []
for i in range(100):
    lo, hi = t_interval(rng.normal(mu, 10, size=n))
    if not lo <= mu <= hi:
        misses.append((i, round(lo, 1), round(hi, 1)))
print(f"{100 - len(misses)} of 100 intervals contain mu = 50")
print("the misses:", misses)
```

Expected output:

```text
96 of 100 intervals contain mu = 50
the misses: [(21, 50.6, 57.7), (28, 41.9, 49.9), (41, 50.4, 57.6), (53, 50.7, 60.3)]
```

Four misses in 100. Nothing about a missed interval looks wrong when you compute it; interval 21 has the same width and shape as any other. That is why the 95% is a property of the method.

### Step 3: measure coverage properly

`coverage(make_interval, sample, truth)` repeats an experiment many times and counts hits. We compare three methods at a tiny sample size, n = 5, where mistakes show.

```python
from confidence_intervals import coverage

def z_with_s(data):
    """A common mistake: use the z value 1.96 with the sample standard deviation."""
    se = data.std(ddof=1) / np.sqrt(data.size)
    return data.mean() - 1.96 * se, data.mean() + 1.96 * se

draw5 = lambda r: r.normal(50, 10, size=5)
print(f"z, sigma known: {coverage(lambda d: z_interval(d, 10), draw5, 50):.3f}")
print(f"t, sigma unknown: {coverage(t_interval, draw5, 50):.3f}")
print(f"z with s (wrong): {coverage(z_with_s, draw5, 50):.3f}")
```

Expected output:

```text
z, sigma known: 0.949
t, sigma unknown: 0.947
z with s (wrong): 0.878
```

Using 1.96 with an estimated σ at n = 5 promises 95% and delivers about 88%. The t quantile (2.776) is exactly the correction for the extra noise in s.

### Step 4: proportions, Wald versus Wilson

A rare event: true rate p = 0.1, n = 20 trials.

```python
from confidence_intervals import wald_interval, wilson_interval

p, n = 0.1, 20
draw_k = lambda r: int(r.binomial(n, p))
print(f"Wald coverage:   {coverage(lambda k: wald_interval(k, n), draw_k, p):.3f}")
print(f"Wilson coverage: {coverage(lambda k: wilson_interval(k, n), draw_k, p):.3f}")
print("k=0 of 20, Wald:", np.round(wald_interval(0, 20), 3), " Wilson:", np.round(wilson_interval(0, 20), 3))
print("174 of 200 correct, Wilson:", np.round(wilson_interval(174, 200), 3))
```

Expected output:

```text
Wald coverage:   0.874
Wilson coverage: 0.957
k=0 of 20, Wald: [0. 0.]  Wilson: [0.    0.161]
174 of 200 correct, Wilson: [0.816 0.91 ]
```

When no event occurs the Wald interval collapses to a single point; Wilson still says "the rate could be as high as 16%". The last line answers the question from *Why this matters*: 87% accuracy on 200 examples is compatible with anything from about 82% to 91%, so a 2-point gain over the old model is well within the noise (comparing two models properly is a test, next chapter).

### Step 5: a bootstrap interval and its coverage

Exponential data is skewed, and n = 15 is small. The true mean is 2.

```python
from confidence_intervals import bootstrap_percentile_interval

skewed = rng.exponential(scale=2.0, size=15)
print("bootstrap 95% for the mean:", np.round(bootstrap_percentile_interval(skewed), 3))
print("t-interval for the mean:   ", np.round(t_interval(skewed), 3))

draw_exp = lambda r: r.exponential(2.0, size=15)
boot_cov = coverage(lambda d: bootstrap_percentile_interval(d, n_boot=1_000), draw_exp, 2.0, n_rep=1_000)
t_cov = coverage(t_interval, draw_exp, 2.0, n_rep=1_000)
print(f"coverage at n=15: bootstrap {boot_cov:.3f}, t {t_cov:.3f}")
```

Expected output:

```text
bootstrap 95% for the mean: [1.112 2.628]
t-interval for the mean:    [0.963 2.693]
coverage at n=15: bootstrap 0.878, t 0.896
```

Both fall short of 95% with skewed data and n = 15; the bootstrap is not magic at small n. Simulation is the only way to know, and it is cheap. (With 1,000 repetitions a coverage estimate near 0.9 has a standard error of about √(0.9·0.1/1000) ≈ 0.01, so treat the third decimal loosely.)

### Step 6: width shrinks like 1/√n

```python
for n in [25, 100, 400, 1600]:
    lo, hi = t_interval(rng.normal(50, 10, size=n))
    print(f"n={n:>5}: width = {hi - lo:.2f}")
```

Expected output:

```text
n=   25: width = 7.34
n=  100: width = 3.91
n=  400: width = 1.94
n= 1600: width = 0.98
```

Each fourfold increase in n roughly halves the width. It is not exact because each sample's s is random and the t quantile shrinks slightly as n grows.

## Use it

SciPy and statsmodels have these intervals built in. Check that ours agree.

```python
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

ci = stats.t.interval(0.95, df=x.size - 1, loc=x.mean(), scale=stats.sem(x))
print("scipy t-interval:  ", np.round(ci, 2), " ours:", np.round(t_interval(x), 2))

print("statsmodels wilson:", np.round(proportion_confint(174, 200, method="wilson"), 4),
      " ours:", np.round(wilson_interval(174, 200), 4))
print("statsmodels normal:", np.round(proportion_confint(174, 200, method="normal"), 4),
      " ours:", np.round(wald_interval(174, 200), 4))

res = stats.bootstrap((skewed,), np.mean, confidence_level=0.95, method="percentile",
                      n_resamples=10_000, rng=np.random.default_rng(0))
print("scipy bootstrap percentile:", np.round([res.confidence_interval.low, res.confidence_interval.high], 3))
```

Expected output:

```text
scipy t-interval:   [44.08 52.25]  ours: [44.08 52.25]
statsmodels wilson: [0.8163 0.9097]  ours: [0.8163 0.9097]
statsmodels normal: [0.8234 0.9166]  ours: [0.8234 0.9166]
scipy bootstrap percentile: [1.112 2.628]
```

The bootstrap interval matches ours (1.112, 2.628) to three decimals here; with a different random generator the resamples differ and so would the last digits, since both are estimates of the same interval. `scipy.stats.bootstrap` defaults to `method="BCa"` (bias-corrected and accelerated), which usually covers better than the plain percentile method for skewed statistics.

## Common mistakes

- **"There is a 95% chance the true value is in this interval."** That is the credible-interval statement. The confidence statement is about the method: 95% of intervals built this way contain the truth.
- **Using z = 1.96 with an estimated standard deviation on small samples.** Use the t quantile with n − 1 degrees of freedom. Step 3 showed 88% real coverage at n = 5.
- **Using the Wald interval for rare events or small n.** It can have coverage far below nominal and collapses to zero width when k = 0 or k = n. Use Wilson (`method="wilson"`).
- **Reading overlap as "no significant difference".** Two 95% intervals can overlap while the difference between the groups is significant at 5%; the interval for a difference is narrower than the two individual intervals laid end to end, because standard errors add as squares: √(se₁² + se₂²) < se₁ + se₂. Build the interval for the difference directly.
- **Confusing a confidence interval for the mean with a prediction interval for a new observation.** The mean's interval shrinks to zero as n grows; an interval for a single new value never gets narrower than the spread of the data itself.
- **Treating dependent data as independent.** Ten measurements from each of 20 users are not 200 independent points. The formulas above assume independence and will be too narrow.

## Summary

- A 1 − α confidence interval is a procedure whose interval contains the fixed true value in a fraction 1 − α of repeated experiments (its coverage).
- Mean, σ known: x̄ ± z·σ/√n. σ unknown: x̄ ± t₁₋α/₂, n−1 · s/√n.
- Proportions: prefer Wilson over Wald, especially for small n or p near 0 or 1.
- Bootstrap percentile intervals work for any statistic but can undercover at small n; check by simulation.
- Width ∝ 1/√n: four times the data halves the interval.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Neyman, J. (1937). Outline of a theory of statistical estimation based on the classical theory of probability. *Philosophical Transactions of the Royal Society A*, 236(767), 333–380. https://doi.org/10.1098/rsta.1937.0005
- Student (1908). The probable error of a mean. *Biometrika*, 6(1), 1–25. https://doi.org/10.1093/biomet/6.1.1
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212. https://doi.org/10.1080/01621459.1927.10502953
- Brown, L. D., Cai, T. T., DasGupta, A. (2001). Interval estimation for a binomial proportion. *Statistical Science*, 16(2), 101–133. https://doi.org/10.1214/ss/1009213286
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists*, 1st ed. O'Reilly. Chapter 2, "Confidence Intervals" and "The Bootstrap".
- Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC. Chapters 12–14 (bootstrap confidence intervals).
