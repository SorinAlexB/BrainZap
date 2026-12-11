# 2.14 Integrals and areas

> Track: **Core** · Time: ~60 min · Prerequisites: [2.9 Derivatives](../09-derivatives/README.md)
>
> You will be able to: compute an integral as a limit of sums and with the fundamental theorem of calculus, approximate one numerically with error you can predict, and estimate high-dimensional integrals with Monte Carlo sampling and a standard error.

**Origin.** Newton and Leibniz independently found, in the late 17th century, that integration undoes differentiation (the fundamental theorem of calculus). Bernhard Riemann gave the definition of the integral as a limit of sums in 1854 ([Kline 1972](#references)). Monte Carlo integration, estimating an integral by averaging the function at random points, was named and published by Nicholas Metropolis and Stanisław Ulam in 1949 ([Metropolis and Ulam 1949](#references)).

## Why this matters

Probability lives on integrals. The probability that a continuous quantity lands in an interval is the area under its density there, an expected value is an integral, and a density must integrate to 1, which is why so much of Bayesian ML is a fight with a normalizing integral nobody can compute exactly. The ROC AUC you will report for classifiers in Part 6 is literally an area computed with the trapezoid rule. Monte Carlo estimates, averages over random samples, are how reinforcement learning estimates returns and how variational autoencoders estimate their loss. You need to know what these numbers mean and how accurate they are.

## Intuition

What is the area under f(x) = x² between x = 0 and x = 1? Cut [0, 1] into 4 strips of width ¼ and approximate each strip by a rectangle.

| Rule | Heights used | Sum of areas |
| --- | --- | --- |
| left end | f(0), f(¼), f(½), f(¾) = 0, 1/16, 4/16, 9/16 | 14/64 = 0.21875 |
| right end | f(¼), f(½), f(¾), f(1) = 1/16, 4/16, 9/16, 1 | 30/64 = 0.46875 |
| midpoint | f(⅛), f(⅜), f(⅝), f(⅞) | 21/64 = 0.328125 |

The true area is 1/3 ≈ 0.3333. The left sum is too small (the curve rises across each strip), the right sum too big, and the midpoint sum is already close. With more strips all three approach 1/3. The integral is that limit.

## The idea, precisely

### The definite integral

Split [a, b] into n pieces of width h = (b − a)/n and pick a point cᵢ in piece i. The **Riemann sum** is

```text
Sₙ = Σ_{i=1}^{n} f(cᵢ) · h.
```

If Sₙ approaches the same number however the points cᵢ are chosen, as n → ∞, that number is the **definite integral** ∫ₐᵇ f(x) dx. Every continuous function on a closed interval is integrable in this sense. Where f is negative its rectangles count negatively, so the integral is a signed area.

Two properties follow from the sums directly: the integral is linear, ∫(αf + βg) = α∫f + β∫g, and it is additive over intervals: the integral from a to c equals the integral from a to b plus the integral from b to c.

### The fundamental theorem of calculus

Sums are slow by hand. The shortcut: let A(x) = ∫ₐˣ f(t) dt be the area from a up to x. Moving x a little to x + h adds a thin strip of width h and height about f(x), so A(x + h) − A(x) ≈ f(x)·h and

```text
(1)  d/dx ∫ₐˣ f(t) dt = f(x)          for continuous f.
```

So the area function is an **antiderivative** of f: a function whose derivative is f. Any two antiderivatives differ by a constant (their difference has derivative 0), so for any antiderivative F of f,

```text
(2)  ∫ₐᵇ f(x) dx = F(b) − F(a).
```

Check with the intuition example: F(x) = x³/3 has F' = x², so ∫₀¹ x² dx = 1/3 − 0 = 1/3.

Antiderivatives you will use, each found by reading a derivative rule from [2.9](../09-derivatives/README.md) backwards:

| f(x) | antiderivative F(x) |
| --- | --- |
| xⁿ (n ≠ −1) | xⁿ⁺¹/(n + 1) |
| 1/x (x > 0) | log x |
| eˣ | eˣ |
| e^(−λx) | −e^(−λx)/λ |
| cos x | sin x |

The chain rule read backwards gives **substitution**: ∫ f(g(x)) g'(x) dx = F(g(x)). The product rule read backwards gives **integration by parts**: ∫ u v' dx = u v − ∫ u' v dx. Example of substitution: ∫₀¹ 2x e^(x²) dx, with g(x) = x², equals e^(x²) evaluated from 0 to 1, that is e − 1.

### Integrals over infinite ranges

An integral to infinity is the limit of integrals to a growing bound. The exponential density with rate 1 has total area

```text
∫₀^∞ e^(−x) dx = lim_{b→∞} (1 − e^(−b)) = 1,
```

as a probability density must. The standard normal density uses the Gaussian integral ∫ e^(−x²/2) dx = √(2π) over the whole real line. It has no elementary antiderivative; the classic proof squares the integral and switches to polar coordinates, where the Jacobian factor r from [2.11](../11-chain-rule-and-jacobians/README.md) makes it solvable. We check it numerically below.

### How accurate is a numerical rule?

When no antiderivative is available, or f is only known at sample points, approximate. For a function with a continuous second derivative, using n pieces of width h:

| Rule | Error (exact − approximation) | Shrinks like |
| --- | --- | --- |
| left / right Riemann sum | about ±(h/2)(f(b) − f(a)) | 1/n |
| midpoint | (b − a) h² f''(ξ) / 24 for some ξ in [a, b] | 1/n² |
| trapezoid: h·(f₀/2 + f₁ + ... + fₙ₋₁ + fₙ/2) | −(b − a) h² f''(ξ) / 12 | 1/n² |

(Süli and Mayers 2003, ch. 7.) Doubling n halves the error of a one-sided sum and quarters the error of midpoint and trapezoid. For x² on [0, 1] the midpoint error is exactly h²/12: with n = 4, 1/192 ≈ 0.0052, which is 1/3 − 21/64.

### Monte Carlo integration

Rectangle rules need a grid. In d dimensions a grid with m points per axis has mᵈ points: 10 points per axis in 20 dimensions is 10²⁰ evaluations. That is the **curse of dimensionality**.

Monte Carlo avoids grids. Let U be uniformly random on a region Ω of volume V. The average value of f over Ω is the integral divided by the volume, so

```text
∫_Ω f(x) dx = V · E[f(U)]  ≈  V · (1/N) Σ_{k=1}^{N} f(uₖ),     u₁, ..., u_N independent uniform samples.
```

How accurate? The average of N independent copies of a random quantity with standard deviation σ has standard deviation σ/√N (Part 3 proves this; [3.7](../../03-probability-and-statistics/07-lln-and-clt/README.md) adds that the average is roughly normal). So the **standard error** of the estimate is V·σ_f/√N, where σ_f is the standard deviation of f(U), which you estimate from the same samples. Two consequences:

- The error shrinks like 1/√N **in any dimension**. That is why Monte Carlo wins in high dimensions.
- It shrinks slowly: 100 times more samples for one more correct digit. In one dimension the trapezoid rule's 1/n² is far better.

## Build it

The functions live in [`src/integration.py`](src/integration.py).

### Step 1: Riemann sums

```python
import math

import numpy as np


def riemann_sum(f, a, b, n, rule="midpoint"):
    h = (b - a) / n
    offset = {"left": 0.0, "right": 1.0, "midpoint": 0.5}[rule]
    x = a + (np.arange(n) + offset) * h
    return h * np.sum(f(x))


square = lambda x: x**2
for rule in ["left", "right", "midpoint"]:
    print(f"{rule:>8}: n=4 -> {riemann_sum(square, 0, 1, 4, rule):.6f}, "
          f"n=1000 -> {riemann_sum(square, 0, 1, 1000, rule):.6f}")
print(f"   exact: 1/3 = {1 / 3:.6f}")
```

Expected output:

```text
    left: n=4 -> 0.218750, n=1000 -> 0.332834
   right: n=4 -> 0.468750, n=1000 -> 0.333833
midpoint: n=4 -> 0.328125, n=1000 -> 0.333333
   exact: 1/3 = 0.333333
```

### Step 2: the trapezoid rule and convergence rates

Measure the error on ∫₀¹ eˣ dx = e − 1 as n doubles. The ratio of successive errors reveals the rate: 2 means 1/n, 4 means 1/n².

```python
from integration import trapezoid

exact = math.e - 1
print(f"{'n':>5} {'left err':>10} {'midpoint err':>13} {'trapezoid err':>14}")
prev = None
for n in [10, 20, 40, 80]:
    errs = (abs(riemann_sum(np.exp, 0, 1, n, "left") - exact),
            abs(riemann_sum(np.exp, 0, 1, n, "midpoint") - exact),
            abs(trapezoid(np.exp, 0, 1, n) - exact))
    print(f"{n:>5} {errs[0]:>10.2e} {errs[1]:>13.2e} {errs[2]:>14.2e}")
    if prev:
        print(f"{'ratio':>5} {prev[0] / errs[0]:>10.2f} {prev[1] / errs[1]:>13.2f} {prev[2] / errs[2]:>14.2f}")
    prev = errs
```

Expected output:

```text
    n   left err  midpoint err  trapezoid err
   10   8.45e-02      7.16e-04       1.43e-03
   20   4.26e-02      1.79e-04       3.58e-04
ratio       1.98          4.00           4.00
   40   2.14e-02      4.47e-05       8.95e-05
ratio       1.99          4.00           4.00
   80   1.07e-02      1.12e-05       2.24e-05
ratio       2.00          4.00           4.00
```

The trapezoid error is about twice the midpoint error, with the opposite sign, just as the table predicts (h²/12 against h²/24).

### Step 3: the fundamental theorem, numerically

Integrate a derivative and you get the change in the function. Differentiate a running integral and you get the function back.

```python
from integration import cumulative_trapezoid

x = np.linspace(0, 2, 2001)
F = np.sin(x) * np.exp(-x)                                   # some function
f = (np.cos(x) - np.sin(x)) * np.exp(-x)                    # its derivative, by the product rule
area = cumulative_trapezoid(f, x)
print(f"integral of F' over [0, 2]: {area[-1]:.6f}   F(2) - F(0): {F[-1] - F[0]:.6f}")

running = cumulative_trapezoid(np.cos(x), x)                 # A(x) = integral of cos from 0 to x
slope = np.gradient(running, x)                              # numerical derivative of A
print(f"max |A'(x) - cos(x)|: {np.max(np.abs(slope - np.cos(x))):.1e}")   # largest at the two ends, where np.gradient is one-sided
```

Expected output:

```text
integral of F' over [0, 2]: 0.123060   F(2) - F(0): 0.123060
max |A'(x) - cos(x)|: 4.5e-04
```

### Step 4: Monte Carlo in one dimension

Estimate ∫₀¹ eˣ dx with N random points and watch the error fall like 1/√N.

```python
from integration import monte_carlo

rng = np.random.default_rng(0)
print(f"{'N':>8} {'estimate':>9} {'std error':>10} {'actual error':>13}")
for N in [100, 10_000, 1_000_000]:
    est, se = monte_carlo(lambda u: np.exp(u[:, 0]), [0.0], [1.0], N, rng)
    print(f"{N:>8} {est:>9.5f} {se:>10.5f} {abs(est - exact):>13.5f}")
```

Expected output:

```text
       N  estimate  std error  actual error
     100   1.80910    0.05284       0.09082
   10000   1.71710    0.00491       0.00118
 1000000   1.71866    0.00049       0.00038
```

Each factor of 100 in N cuts the standard error by 10. The actual error is usually within one or two standard errors; that is what a standard error means. With 80 points the trapezoid rule was already accurate to 2 × 10⁻⁵, which a million random points do not reach: in one dimension, use a grid rule.

### Step 5: where Monte Carlo wins

Integrate g(x) = x₁² + ... + x₈² over the 8-dimensional unit cube. The exact answer is 8 × (1/3) = 8/3. Give both methods the same budget of 4⁸ = 65,536 function evaluations: a midpoint grid with 4 points per axis, or 65,536 random points.

```python
import itertools

d, m = 8, 4
exact_d = d / 3
g = lambda pts: np.sum(pts**2, axis=1)

mids = (np.arange(m) + 0.5) / m
grid = np.array(list(itertools.product(mids, repeat=d)))       # m**d points, the grid's whole budget
grid_est = g(grid).mean()                                      # volume is 1
mc_est, mc_se = monte_carlo(g, np.zeros(d), np.ones(d), m**d, np.random.default_rng(1))

print(f"evaluations: {m**d:,}")
print(f"grid midpoint error: {abs(grid_est - exact_d):.4f}")
print(f"Monte Carlo error:   {abs(mc_est - exact_d):.4f}  (standard error {mc_se:.4f})")
```

Expected output:

```text
evaluations: 65,536
grid midpoint error: 0.0417
Monte Carlo error:   0.0006  (standard error 0.0033)
```

The grid's error is 8 × 1/(12 · 4²) = 1/24 ≈ 0.0417, a fixed bias from using only 4 points per axis. Monte Carlo's error is governed by its standard error, about 0.003 here (this run happened to land closer). Its 1/√N rate is the same in 80 dimensions, where a grid with 4 points per axis would need 4⁸⁰ evaluations; only σ_f changes with the dimension (for this g it grows like √d).

## Use it

SciPy's `quad` uses adaptive Gauss-Kronrod rules and reports its own error estimate; NumPy and SciPy provide the trapezoid and Simpson rules for sampled data.

```python
from scipy import integrate

val, err_est = integrate.quad(np.exp, 0, 1)
print(f"quad: {val:.12f} (claimed error {err_est:.0e}), exact {exact:.12f}")

gauss, _ = integrate.quad(lambda t: np.exp(-t**2 / 2), -np.inf, np.inf)
print(f"Gaussian integral: {gauss:.10f}, sqrt(2 pi) = {math.sqrt(2 * math.pi):.10f}")
print(f"exponential density total area: {integrate.quad(lambda t: np.exp(-t), 0, np.inf)[0]:.10f}")

xs = np.linspace(0, 1, 81)
print(f"np.trapezoid:      {np.trapezoid(np.exp(xs), xs):.8f}  ours: {trapezoid(np.exp, 0, 1, 80):.8f}")
print(f"integrate.simpson: {integrate.simpson(np.exp(xs), x=xs):.8f}")
```

Expected output:

```text
quad: 1.718281828459 (claimed error 2e-14), exact 1.718281828459
Gaussian integral: 2.5066282746, sqrt(2 pi) = 2.5066282746
exponential density total area: 1.0000000000
np.trapezoid:      1.71830420  ours: 1.71830420
integrate.simpson: 1.71828183
```

And the ML use you will meet first: the area under a classifier's ROC curve is a trapezoid-rule integral over the points of the curve.

```python
from sklearn.metrics import auc, roc_auc_score, roc_curve

rng = np.random.default_rng(2)
labels = rng.integers(0, 2, size=500)
scores = labels + rng.normal(scale=1.0, size=500)       # informative but noisy scores
fpr, tpr, _ = roc_curve(labels, scores)
print(f"roc_auc_score:            {roc_auc_score(labels, scores):.6f}")
print(f"trapezoid under ROC curve: {np.trapezoid(tpr, fpr):.6f}")
print(f"sklearn.metrics.auc:       {auc(fpr, tpr):.6f}")
```

Expected output:

```text
roc_auc_score:            0.793337
trapezoid under ROC curve: 0.793337
sklearn.metrics.auc:       0.793337
```

## Common mistakes

- **Treating the integral as unsigned area.** ∫₀^(2π) sin x dx = 0, not 4. If you want the area between the curve and the axis, integrate |f|.
- **Forgetting the volume factor in Monte Carlo.** The sample mean estimates the average of f; the integral is that times the volume of the region. On [0, 2] the factor is 2.
- **Reporting a Monte Carlo estimate without its standard error.** 3.1416 from 1,000 samples and from 10⁸ samples are different claims. Always report σ/√N.
- **Using Monte Carlo in one or two dimensions.** A trapezoid or Simpson rule (or `scipy.integrate.quad`) is many orders of magnitude more accurate for the same work on smooth functions.
- **Integrating a density on a finite window and calling it 1.** Heavy-tailed densities put real probability far out. Check the tails or integrate to ±∞ with `quad`.

## Summary

- The definite integral is the limit of Riemann sums Σ f(cᵢ)·h; it is a signed area.
- Fundamental theorem: d/dx ∫ₐˣ f = f(x), and ∫ₐᵇ f = F(b) − F(a) for any antiderivative F.
- One-sided sums have error O(1/n); midpoint and trapezoid O(1/n²), with errors (b − a)h²f''/24 and −(b − a)h²f''/12.
- Monte Carlo: ∫_Ω f ≈ V × mean of f at N uniform points, with standard error V σ_f/√N in any dimension.
- Grids suffer the curse of dimensionality; Monte Carlo does not, but converges slowly. Use grids in low dimension, sampling in high dimension.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kline, M. (1972). *Mathematical Thought from Ancient to Modern Times*. Oxford University Press. Chapters on the calculus of Newton and Leibniz and on Riemann's integral.
- Metropolis, N., Ulam, S. (1949). The Monte Carlo method. *Journal of the American Statistical Association*, 44(247), 335–341. https://doi.org/10.1080/01621459.1949.10483310
- Süli, E., Mayers, D. F. (2003). *An Introduction to Numerical Analysis*. Cambridge University Press. Chapter 7, "Numerical integration I".
- Robert, C. P., Casella, G. (2004). *Monte Carlo Statistical Methods*, 2nd ed. Springer. Chapter 3. https://doi.org/10.1007/978-1-4757-4145-2
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. §6.4 (integrals as expectations). https://mml-book.com
