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

### Change of variables

Inverse transform sampling turns a uniform U into X = F⁻¹(U). The reverse direction is just as useful.

**The probability integral transform.** If X has a continuous CDF F, then F(X) is uniform on (0, 1). For 0 < u < 1, using the generalised inverse and continuity of F,

```text
P(F(X) ≤ u) = P(X ≤ F⁻¹(u)) = F(F⁻¹(u)) = u.
```

So whatever the shape of X, pushing it through its own CDF gives the flat distribution. This is why p-values of a continuous test statistic under the null hypothesis are uniform ([3.11](../11-hypothesis-testing/README.md)), and why a histogram of F(data) that is not flat tells you F is the wrong model.

**One variable, monotone g.** Let Y = g(X) with g strictly monotone and differentiable. If g is increasing, {g(X) ≤ y} = {X ≤ g⁻¹(y)}, so F_Y(y) = F_X(g⁻¹(y)); if g is decreasing, the inequality flips and F_Y(y) = 1 − F_X(g⁻¹(y)). Differentiating by the chain rule,

```text
increasing:  f_Y(y) =  f_X(g⁻¹(y)) · d g⁻¹/dy
decreasing:  f_Y(y) = −f_X(g⁻¹(y)) · d g⁻¹/dy        (the derivative is negative, so f_Y ≥ 0)
both:        f_Y(y) =  f_X(g⁻¹(y)) · |d g⁻¹/dy|.
```

The factor |dg⁻¹/dy| says how much the map stretches or squeezes the axis: probability mass in a small interval is conserved, so where g⁻¹ is steep the density must be thinner.

**Several variables.** For Y = g(X) with g: ℝⁿ → ℝⁿ one-to-one and differentiable, the stretching factor of one variable becomes the absolute determinant of the Jacobian ([2.11](../../02-math-foundations/11-chain-rule-and-jacobians/README.md)) of the inverse map, which scales volumes ([2.7](../../02-math-foundations/07-eigenvalues-and-eigenvectors/README.md)):

```text
f_Y(y) = f_X(g⁻¹(y)) · |det J_{g⁻¹}(y)|,       J_{g⁻¹}(y) = ∂g⁻¹(y)/∂y.
```

This is the formula behind normalizing flows: stack invertible maps whose Jacobian determinants are cheap, and the density of the output follows.

*Worked example 1: a linear map of a Gaussian.* Let X ~ N(μ, Σ) in ℝⁿ and Y = AX + b with A invertible. Then g⁻¹(y) = A⁻¹(y − b), the Jacobian is A⁻¹ with |det A⁻¹| = 1/|det A|, and

```text
f_Y(y) = (2π)^(−n/2) |Σ|^(−1/2) exp(−½ (A⁻¹(y − b) − μ)ᵀ Σ⁻¹ (A⁻¹(y − b) − μ)) / |det A|.
```

Write A⁻¹(y − b) − μ = A⁻¹(y − (Aμ + b)). The quadratic form becomes (y − m)ᵀ(AΣAᵀ)⁻¹(y − m) with m = Aμ + b, because (A⁻¹)ᵀΣ⁻¹A⁻¹ = (AΣAᵀ)⁻¹; and |det A|·|Σ|^(1/2) = |AΣAᵀ|^(1/2) since det(AΣAᵀ) = (det A)² det Σ. So Y ~ N(Aμ + b, AΣAᵀ), with no moment calculation.

*Worked example 2: polar coordinates.* For a point (X₁, X₂) with independent standard normal entries, write X₁ = R cos Θ, X₂ = R sin Θ. The map (r, θ) ↦ (r cos θ, r sin θ) has Jacobian determinant r, so f(r, θ) = (1/2π) e^(−r²/2) · r for r > 0 and 0 ≤ θ < 2π. The density factorizes: Θ is uniform on [0, 2π), and R has density r e^(−r²/2) (the Rayleigh distribution), with CDF 1 − e^(−r²/2). This is the idea behind the Box–Muller method for generating normal samples from uniform ones.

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

### Step 7: change of variables, checked by simulation

```python
from scipy import stats as st
from random_variables import (density_after_affine_map, density_of_monotone_transform,
                              probability_integral_transform)

rs = np.random.default_rng(7)
n = 100_000

# increasing g: Y = exp(X), X ~ N(0, 1)  (lognormal);  g^-1(y) = ln y, d g^-1/dy = 1/y
x = rs.normal(size=n)
f_log = density_of_monotone_transform(st.norm.pdf, np.log, lambda y: 1 / y)
grid = np.array([0.3, 1.0, 2.5])
print("lognormal density, formula vs scipy:", np.round(f_log(grid), 5), np.allclose(f_log(grid), st.lognorm(1).pdf(grid)))
print(f"KS distance of exp(X) to the lognormal CDF: {ks_distance(np.exp(x), st.lognorm(1).cdf):.4f}")

# decreasing g: Y = 1/X, X ~ Uniform(1, 2);  g^-1(y) = 1/y, |d g^-1/dy| = 1/y^2, density 1/y^2 on [1/2, 1]
u12 = rs.uniform(1, 2, size=n)
f_inv = density_of_monotone_transform(lambda t: ((t >= 1) & (t <= 2)) * 1.0, lambda y: 1 / y, lambda y: -1 / y**2)
print("1/X density at 0.6, 0.9:", np.round(f_inv(np.array([0.6, 0.9])), 4), " 1/0.6^2 =", round(1 / 0.36, 4))
print(f"KS distance of 1/X to its CDF 2 - 1/y: {ks_distance(1 / u12, lambda y: np.clip(2 - 1 / y, 0, 1)):.4f}")

# the probability integral transform: F(X) is uniform
print(f"KS distance of F(X) to Uniform(0,1): {ks_distance(probability_integral_transform(x, st.norm.cdf), lambda t: np.clip(t, 0, 1)):.4f}")
z = np.sqrt(30) * rs.normal(size=(20_000, 30)).mean(axis=1)             # z-statistics under the null
pvals = 2 * (1 - st.norm.cdf(np.abs(z)))
print(f"p-values under the null: KS distance to Uniform(0,1) = {ks_distance(pvals, lambda t: np.clip(t, 0, 1)):.4f}, share below 0.05 = {(pvals < 0.05).mean():.4f}")

# a linear map of a Gaussian: Y = A X + b is N(A mu + b, A Sigma A^T)
mu, Sigma = np.array([1.0, -1.0]), np.array([[2.0, 0.5], [0.5, 1.0]])
A, b = np.array([[1.0, 2.0], [-1.0, 0.5]]), np.array([0.5, 3.0])
f_x = lambda t: st.multivariate_normal(mu, Sigma).pdf(t)
f_y = density_after_affine_map(f_x, A, b)
pts = rs.normal(size=(5, 2)) * 2
ref = st.multivariate_normal(A @ mu + b, A @ Sigma @ A.T).pdf(pts)
print("density from the formula equals N(A mu + b, A Sigma A^T):", np.allclose(f_y(pts), ref))

# polar coordinates: R = sqrt(X1^2 + X2^2) is Rayleigh
r = np.sqrt((rs.normal(size=(n, 2)) ** 2).sum(axis=1))
print(f"KS distance of R to the Rayleigh CDF 1 - exp(-r^2/2): {ks_distance(r, lambda t: 1 - np.exp(-t**2 / 2)):.4f}")
```

Expected output:

```text
lognormal density, formula vs scipy: [0.6442  0.39894 0.10487] True
KS distance of exp(X) to the lognormal CDF: 0.0019
1/X density at 0.6, 0.9: [2.7778 1.2346]  1/0.6^2 = 2.7778
KS distance of 1/X to its CDF 2 - 1/y: 0.0029
KS distance of F(X) to Uniform(0,1): 0.0019
p-values under the null: KS distance to Uniform(0,1) = 0.0044, share below 0.05 = 0.0486
density from the formula equals N(A mu + b, A Sigma A^T): True
KS distance of R to the Rayleigh CDF 1 - exp(-r^2/2): 0.0021
```

Every KS distance lies inside the 95% DKW band for its sample size (0.0043 for n = 100,000, 0.0096 for the 20,000 tests), so the formulas and the simulations agree.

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
- Change of variables: for monotone g, f_Y(y) = f_X(g⁻¹(y))·|dg⁻¹/dy|; in n dimensions multiply by |det J_{g⁻¹}(y)|. The probability integral transform F(X) is uniform (it makes null p-values uniform), and Y = AX + b with X ~ N(μ, Σ) is N(Aμ + b, AΣAᵀ).
- The empirical CDF F_n converges uniformly to F; sup |F_n − F| is the KS statistic, of order 1/√n, with the DKW 95% band sqrt(ln 40 / (2n)).

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Kolmogorov, A. N. (1933). *Grundbegriffe der Wahrscheinlichkeitsrechnung*. Springer, Berlin.
- Glivenko, V. (1933). Sulla determinazione empirica delle leggi di probabilità. *Giornale dell'Istituto Italiano degli Attuari*, 4, 92–99. Cantelli, F. P. (1933). Sulla determinazione empirica delle leggi di probabilità. *Giornale dell'Istituto Italiano degli Attuari*, 4, 421–424.
- Dvoretzky, A., Kiefer, J., Wolfowitz, J. (1956). Asymptotic minimax character of the sample distribution function and of the classical multinomial estimator. *Annals of Mathematical Statistics*, 27(3), 642–669. https://doi.org/10.1214/aoms/1177728174
- Massart, P. (1990). The tight constant in the Dvoretzky–Kiefer–Wolfowitz inequality. *Annals of Probability*, 18(3), 1269–1283. https://doi.org/10.1214/aop/1176990746
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Sections 6.2 "Discrete and Continuous Probabilities" and 6.7 "Change of Variables/Inverse Transform" (6.7.1 distribution function technique, 6.7.2 change of variables). https://mml-book.com
- Devroye, L. (1986). *Non-Uniform Random Variate Generation*. Springer. Chapter II, Section 2 (the inversion method). http://luc.devroye.org/rnbookindex.html
- SciPy documentation: `scipy.stats.ecdf`, `scipy.stats.kstest`. https://docs.scipy.org/doc/scipy/reference/stats.html
