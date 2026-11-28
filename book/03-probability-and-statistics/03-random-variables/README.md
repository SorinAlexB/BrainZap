# 3.3 Random variables and distributions

> Track: **Core** · Time: ~75 min · Prerequisites: [3.2 Conditional probability and Bayes' rule](../02-conditional-probability-and-bayes/README.md), [2.14 Integrals and areas](../../02-math-foundations/14-integrals/README.md)
>
> You will be able to: describe a random variable by its PMF, PDF or CDF, compute marginals and conditionals from a joint table, generate samples from any distribution with the inverse transform method, and measure how far data is from a model with the empirical CDF.

**Origin.** Kolmogorov's 1933 axioms defined a random variable as a function on the sample space, which is the definition used here ([Kolmogorov 1933](#references)). In the same year Valery Glivenko and Francesco Cantelli proved that the empirical distribution function of a sample converges uniformly to the true distribution function, the theorem that justifies learning distributions from data.

## Why this matters

Every number a model consumes or produces is the value of a random variable: a pixel, a click count, a waiting time, a predicted class. To simulate data, initialise weights, sample tokens from a language model, or check whether your residuals look like the noise you assumed, you need to describe a random variable precisely and to draw samples from it. Libraries hide this behind `rng.normal()` and `torch.multinomial`. This chapter shows the single trick behind most of them, and the single plot (the empirical CDF) that tells you whether data matches a distribution without any binning choices.

## Intuition

Roll two dice. The outcome is a pair such as (3, 5). A *random variable* turns each outcome into a number, for example the total S = 3 + 5 = 8. Many outcomes map to the same number, and the probability of a value is the total probability of the outcomes that map to it:

| s | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P(S = s) | 1/36 | 2/36 | 3/36 | 4/36 | 5/36 | 6/36 | 5/36 | 4/36 | 3/36 | 2/36 | 1/36 |

That table is the *distribution* of S. Once you have it you can forget the dice.

Now think of a waiting time, such as the seconds until the next request reaches a server. It can be any positive real number, so the chance of *exactly* 2.000... seconds is zero. Instead you describe how probability is *spread* along the line: a density curve whose area over an interval is the probability of landing in it.

## The idea, precisely

**Random variable.** A random variable X is a function from the sample space Ω to the real numbers. We write {X = x} for the event "the set of outcomes ω with X(ω) = x" and {X ≤ x} similarly. Capital letters are random variables; lower-case letters are particular values.

**Discrete random variables** take finitely or countably many values. The *probability mass function* (PMF) is p(x) = P(X = x). It satisfies p(x) ≥ 0 and Σ p(x) = 1.

**Continuous random variables** have a *probability density function* (PDF) f with f(x) ≥ 0, ∫ f(x) dx = 1, and

```text
P(a ≤ X ≤ b) = ∫_a^b f(x) dx
```

A density is not a probability. It can exceed 1 (the density of a variable spread uniformly over [0, 0.5] is 2 there), and P(X = x) = 0 for every single x. Only areas are probabilities.

**Cumulative distribution function.** For any random variable, F(x) = P(X ≤ x). It rises from 0 at −∞ to 1 at +∞, never decreases, and is right-continuous. For a discrete X it is a staircase with a jump of p(x) at each value x. For a continuous X it is continuous (no jumps) and F′(x) = f(x) wherever f is continuous, so P(a < X ≤ b) = F(b) − F(a).

**Quantile function.** The inverse of the CDF, F⁻¹(u) for 0 < u < 1, answers "below which value does a fraction u of the probability lie?". The median is F⁻¹(0.5). When F has flat parts or jumps, use the *generalised inverse* F⁻¹(u) = min{x : F(x) ≥ u}.

**Several random variables.** Two random variables on the same Ω have a *joint* PMF p(x, y) = P(X = x, Y = y). The sum rule recovers each *marginal*, p(x) = Σ_y p(x, y), and the definition of conditional probability gives the *conditional* PMF p(x | y) = p(x, y) / p(y). X and Y are *independent* when p(x, y) = p(x) p(y) for all x, y. For continuous variables replace sums by integrals and PMFs by densities. Section 6.2 of [Deisenroth et al. (2020)](#references) develops these for vectors of random variables.

**Inverse transform sampling.** Let U be uniform on (0, 1) and F a continuous, strictly increasing CDF. Then X = F⁻¹(U) has CDF F. Proof in one line:

```text
P(X ≤ x) = P(F⁻¹(U) ≤ x) = P(U ≤ F(x)) = F(x)
```

The middle step applies the increasing function F to both sides; the last uses P(U ≤ u) = u for a uniform U. With the generalised inverse the same result holds for any CDF, including discrete ones, where it says: draw U, then return the first value whose cumulative probability is at least U. So a source of uniform random numbers plus a quantile function generates any distribution. For example, the exponential distribution with rate λ has F(x) = 1 − e^(−λx) for x ≥ 0. Solving u = 1 − e^(−λx) gives F⁻¹(u) = −ln(1 − u)/λ.

**Functions of a random variable.** If Y = g(X), find F_Y first and differentiate. Example: U uniform on (0, 1) and Y = U². For 0 ≤ y ≤ 1, F_Y(y) = P(U² ≤ y) = P(U ≤ √y) = √y, so f_Y(y) = 1/(2√y). Squaring piles probability up near 0. This "distribution function technique" is Section 6.7.1 of Deisenroth et al.

**Empirical CDF.** Given data x1, ..., xn, the empirical CDF is

```text
F_n(x) = (number of i with xi ≤ x) / n
```

a staircase with a step of 1/n at each data point. The Glivenko–Cantelli theorem says sup_x |F_n(x) − F(x)| → 0 as n → ∞ (with probability 1). The Dvoretzky–Kiefer–Wolfowitz (DKW) inequality, with the constant proved by Massart (1990), makes it quantitative:

```text
P( sup_x |F_n(x) − F(x)| > ε ) ≤ 2 exp(−2nε²)
```

Setting the right side to α = 0.05 gives a 95% band of half-width ε = sqrt(ln(2/α) / (2n)) around F_n that contains the whole true CDF. The largest gap D_n = sup_x |F_n(x) − F(x)| is the Kolmogorov–Smirnov statistic.

## Build it

The functions live in [`src/random_variables.py`](src/random_variables.py).

### Step 1: a random variable on dice, its PMF and CDF

```python
import itertools
from collections import Counter
from fractions import Fraction

import numpy as np

two = list(itertools.product(range(1, 7), repeat=2))


def pmf_of(space, rv):
    """value -> P(rv = value) on equally likely outcomes."""
    counts = Counter(rv(w) for w in space)
    return {v: Fraction(c, len(space)) for v, c in sorted(counts.items())}


total = pmf_of(two, lambda w: w[0] + w[1])
print("PMF:", {s: str(p) for s, p in total.items()})
print("sum of PMF:", sum(total.values()))

cdf = np.cumsum([float(p) for p in total.values()])
print("F(7) =", round(cdf[5], 4), "  F(12) =", round(cdf[-1], 4))
```

Expected output:

```text
PMF: {2: '1/36', 3: '1/18', 4: '1/12', 5: '1/9', 6: '5/36', 7: '1/6', 8: '5/36', 9: '1/9', 10: '1/12', 11: '1/18', 12: '1/36'}
sum of PMF: 1
F(7) = 0.5833   F(12) = 1.0
```

F(7) = 21/36: the staircase CDF adds up the PMF from the left.

### Step 2: joint, marginal, conditional

Let X be the first die and S the total. Their joint PMF lives on pairs (x, s).

```python
def joint_pmf(space, rv_x, rv_y):
    counts = Counter((rv_x(w), rv_y(w)) for w in space)
    return {k: Fraction(c, len(space)) for k, c in sorted(counts.items())}


def marginal(joint, axis):
    out = {}
    for key, p in joint.items():
        out[key[axis]] = out.get(key[axis], 0) + p
    return dict(sorted(out.items()))


def conditional_pmf(joint, y):
    p_y = sum(p for (_, yy), p in joint.items() if yy == y)
    return {x: p / p_y for (x, yy), p in joint.items() if yy == y}


j = joint_pmf(two, lambda w: w[0], lambda w: w[0] + w[1])
print("marginal of S equals the PMF above:", marginal(j, 1) == total)
print("P(X | S = 8):", {x: str(p) for x, p in conditional_pmf(j, 8).items()})
print("P(X | S = 7):", {x: str(p) for x, p in conditional_pmf(j, 7).items()})
print("independent?", all(j.get((x, s), 0) == marginal(j, 0)[x] * marginal(j, 1)[s]
                          for x in range(1, 7) for s in range(2, 13)))
```

Expected output:

```text
marginal of S equals the PMF above: True
P(X | S = 8): {2: '1/5', 3: '1/5', 4: '1/5', 5: '1/5', 6: '1/5'}
P(X | S = 7): {1: '1/6', 2: '1/6', 3: '1/6', 4: '1/6', 5: '1/6', 6: '1/6'}
independent? False
```

Given S = 8 the first die is uniform on 2..6 (X = 1 is impossible). Given S = 7 it is uniform on 1..6, the same as its marginal, matching the event-level independence found in [3.2](../02-conditional-probability-and-bayes/README.md). But X and S are not independent as random variables: independence must hold for *every* pair of values.

### Step 3: a density is not a probability

The exponential distribution with rate λ = 2 has density f(x) = 2e^(−2x) for x ≥ 0. Its value at 0 is 2, yet it is a valid density because its total area is 1.

```python
lam = 2.0
x = np.linspace(0, 20, 200_001)
f = lam * np.exp(-lam * x)
print("f(0) =", f[0])
print("total area      =", round(np.trapezoid(f, x), 6))
mask = (x >= 0.5) & (x <= 1.0)
print("P(0.5 <= X <= 1) by area   =", round(np.trapezoid(f[mask], x[mask]), 6))
print("P(0.5 <= X <= 1) by F(b)-F(a) =", round(np.exp(-lam * 0.5) - np.exp(-lam * 1.0), 6))
```

Expected output:

```text
f(0) = 2.0
total area      = 1.0
P(0.5 <= X <= 1) by area   = 0.232544
P(0.5 <= X <= 1) by F(b)-F(a) = 0.232544
```

### Step 4: inverse transform sampling

Turn uniform numbers into exponential ones with F⁻¹(u) = −ln(1 − u)/λ. `np.log1p(-u)` computes ln(1 − u) accurately when u is tiny.

```python
def exponential_inverse_cdf(u, rate):
    return -np.log1p(-np.asarray(u)) / rate


rng = np.random.default_rng(0)
u = rng.random(200_000)
samples = exponential_inverse_cdf(u, lam)
print(f"sample mean      = {samples.mean():.4f}   theory 1/lambda = {1 / lam:.4f}")
print(f"P(X > 1) sampled = {(samples > 1).mean():.4f}   theory e^-2     = {np.exp(-2):.4f}")
print(f"sample median    = {np.median(samples):.4f}   theory ln2/lambda = {np.log(2) / lam:.4f}")
```

Expected output:

```text
sample mean      = 0.4984   theory 1/lambda = 0.5000
P(X > 1) sampled = 0.1340   theory e^-2     = 0.1353
sample median    = 0.3448   theory ln2/lambda = 0.3466
```

The discrete version: build the cumulative probabilities and find where each uniform lands. Here is a loaded die that rolls a 6 half the time.

```python
def sample_discrete(values, probs, n, seed=0):
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0                                 # guard against rounding just below 1
    rng = np.random.default_rng(seed)
    idx = np.searchsorted(cdf, rng.random(n), side="right")
    return np.asarray(values)[idx]


faces = [1, 2, 3, 4, 5, 6]
probs = [0.1, 0.1, 0.1, 0.1, 0.1, 0.5]
rolls = sample_discrete(faces, probs, 100_000, seed=1)
print("cumulative:", np.cumsum(probs).round(2))
print("observed frequencies:", np.bincount(rolls, minlength=7)[1:] / rolls.size)
```

Expected output:

```text
cumulative: [0.1 0.2 0.3 0.4 0.5 1. ]
observed frequencies: [0.09987 0.09968 0.10073 0.10111 0.09911 0.4995 ]
```

A uniform U in [0.5, 1) lands in the last bucket, so the 6 comes up half the time. `side="right"` makes the bucket for value k the half-open interval [F(k−1), F(k)), which has length exactly p(k). Sampling the next token from a language model's softmax output is this same operation.

### Step 5: the empirical CDF and the Kolmogorov–Smirnov distance

```python
def ecdf(data):
    x = np.sort(np.asarray(data, dtype=float))
    values, counts = np.unique(x, return_counts=True)
    return values, np.cumsum(counts) / x.size


def ks_distance(data, cdf):
    """sup |F_n - F|: check just before and just after every jump."""
    x = np.sort(np.asarray(data, dtype=float))
    n = x.size
    f = cdf(x)
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - f), np.max(f - (i - 1) / n)))


expo_cdf = lambda t: 1 - np.exp(-lam * t)
values, F_n = ecdf([0.3, 0.1, 0.3, 2.0])
print("tiny ECDF:", values, F_n)

for n in [100, 1_000, 10_000, 100_000]:
    d = ks_distance(samples[:n], expo_cdf)
    band = np.sqrt(np.log(2 / 0.05) / (2 * n))
    print(f"n={n:>6}  D_n={d:.4f}  95% DKW band={band:.4f}  sqrt(n)*D_n={np.sqrt(n) * d:.2f}")
```

Expected output:

```text
tiny ECDF: [0.1 0.3 2. ] [0.25 0.75 1.  ]
n=   100  D_n=0.0966  95% DKW band=0.1358  sqrt(n)*D_n=0.97
n=  1000  D_n=0.0378  95% DKW band=0.0429  sqrt(n)*D_n=1.20
n= 10000  D_n=0.0054  95% DKW band=0.0136  sqrt(n)*D_n=0.54
n=100000  D_n=0.0026  95% DKW band=0.0043  sqrt(n)*D_n=0.83
```

The tied value 0.3 makes a jump of 2/4. The distance D_n shrinks like 1/√n: multiplied by √n it stays of order 1 (the last column), and it stays inside the DKW band, as the inequality promises for at least 95% of samples.

### Step 6: the distribution of a function

Check the claim that Y = U² has CDF √y by measuring the KS distance to it, and to a wrong guess (that Y is uniform too).

```python
y = rng.random(50_000) ** 2
print(f"distance to sqrt(y):     {ks_distance(y, np.sqrt):.4f}")
print(f"distance to uniform (y): {ks_distance(y, lambda t: t):.4f}")
print(f"P(Y <= 0.25) sampled = {(y <= 0.25).mean():.4f}, theory = sqrt(0.25) = 0.5")
```

Expected output:

```text
distance to sqrt(y):     0.0047
distance to uniform (y): 0.2472
P(Y <= 0.25) sampled = 0.4970, theory = sqrt(0.25) = 0.5
```

The wrong model is off by about 0.25, which is the largest gap between the true CDF √y and the guess y (reached at y = 1/4). That is far outside the 95% DKW band of 0.0061 for n = 50,000.

## Use it

SciPy represents every distribution as an object with `.pdf`, `.cdf`, `.ppf` (the quantile function, "percent point function") and `.rvs`. Compare with the from-scratch versions.

```python
from scipy import stats

from random_variables import ecdf_eval

expo = stats.expon(scale=1 / lam)          # SciPy uses scale = 1 / rate
q = np.array([0.1, 0.5, 0.9, 0.999])
print("ppf matches our inverse CDF:", np.allclose(expo.ppf(q), exponential_inverse_cdf(q, lam)))

res = stats.kstest(samples[:1_000], expo.cdf)
print(f"scipy KS statistic = {res.statistic:.4f}, ours = {ks_distance(samples[:1_000], expo_cdf):.4f}, "
      f"p-value = {res.pvalue:.3f}")

e = stats.ecdf(samples[:1_000])
pts = np.array([0.1, 0.5, 1.0, 2.0])
print("scipy ECDF matches ours:", np.allclose(e.cdf.evaluate(pts), ecdf_eval(samples[:1_000], pts)))

rng2 = np.random.default_rng(1)
choice = rng2.choice(faces, size=100_000, p=probs)
print("rng.choice frequencies:", np.bincount(choice, minlength=7)[1:] / choice.size)
```

Expected output:

```text
ppf matches our inverse CDF: True
scipy KS statistic = 0.0378, ours = 0.0378, p-value = 0.112
scipy ECDF matches ours: True
rng.choice frequencies: [0.09987 0.09968 0.10073 0.10111 0.09911 0.4995 ]
```

`rng.choice` with the same seed produced exactly our frequencies, because for weighted sampling it does the same thing: cumulative sums and a search for each uniform draw. The p-value is explained in chapter [3.11](../11-hypothesis-testing/README.md); here, a large value means the sample is consistent with the exponential model.

## Common mistakes

- **Reading a density as a probability.** f(x) = 2 does not mean "probability 2". Only the area under f over an interval is a probability, and P(X = x) = 0 for a continuous X.
- **Mixing up rate and scale.** The exponential with rate λ has mean 1/λ. SciPy's `stats.expon(scale=...)` and NumPy's `rng.exponential(scale)` both take the *scale* 1/λ. Passing λ where the scale is expected silently gives the wrong distribution.
- **Assuming a function of a variable has the "same shape".** If U is uniform, U² is not. Derive F_Y(y) = P(g(X) ≤ y) instead of guessing.
- **Judging fit by a histogram alone.** Histograms change shape with the bin width. The empirical CDF has no tuning parameter, and its maximum gap to the model has a known scale of about 1/√n.
- **Calling two variables independent because one pair of events is.** Independence of random variables requires p(x, y) = p(x) p(y) for every pair of values.

## Summary

- A random variable maps outcomes to numbers; its distribution is described by a PMF (discrete), a PDF (continuous), or the CDF F(x) = P(X ≤ x) (both).
- Probabilities are sums of the PMF or areas under the PDF; a density can exceed 1. F′ = f and P(a < X ≤ b) = F(b) − F(a).
- Marginal: sum (or integrate) the joint over the other variable; conditional: joint divided by marginal; independence: the joint factorises everywhere.
- Inverse transform: if U ~ Uniform(0, 1) then F⁻¹(U) has CDF F. Exponential: −ln(1 − U)/λ. Discrete: search the cumulative probabilities.
- The empirical CDF F_n converges uniformly to F; sup |F_n − F| is the KS statistic, of order 1/√n, with the DKW 95% band sqrt(ln 40 / (2n)).

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Kolmogorov, A. N. (1933). *Grundbegriffe der Wahrscheinlichkeitsrechnung*. Springer, Berlin.
- Glivenko, V. (1933). Sulla determinazione empirica delle leggi di probabilità. *Giornale dell'Istituto Italiano degli Attuari*, 4, 92–99. Cantelli, F. P. (1933). Sulla determinazione empirica delle leggi di probabilità. *Giornale dell'Istituto Italiano degli Attuari*, 4, 421–424.
- Dvoretzky, A., Kiefer, J., Wolfowitz, J. (1956). Asymptotic minimax character of the sample distribution function and of the classical multinomial estimator. *Annals of Mathematical Statistics*, 27(3), 642–669. https://doi.org/10.1214/aoms/1177728174
- Massart, P. (1990). The tight constant in the Dvoretzky–Kiefer–Wolfowitz inequality. *Annals of Probability*, 18(3), 1269–1283. https://doi.org/10.1214/aop/1176990746
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Sections 6.2 "Discrete and Continuous Probabilities" and 6.7 "Change of Variables/Inverse Transform". https://mml-book.com
- Devroye, L. (1986). *Non-Uniform Random Variate Generation*. Springer. Chapter II, Section 2 (the inversion method). http://luc.devroye.org/rnbookindex.html
- SciPy documentation: `scipy.stats.ecdf`, `scipy.stats.kstest`. https://docs.scipy.org/doc/scipy/reference/stats.html
