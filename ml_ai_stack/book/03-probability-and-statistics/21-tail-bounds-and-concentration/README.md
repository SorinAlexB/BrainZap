# 3.21 Tail bounds and concentration inequalities

> Track: **Deep** · Time: ~75 min · Prerequisites: [3.7 The law of large numbers and the central limit theorem](../07-lln-and-clt/README.md), [3.20 Moment generating functions, transformations and order statistics](../20-mgfs-transformations-and-order-statistics/README.md), [3.10 Confidence intervals](../10-confidence-intervals/README.md)
>
> You will be able to: bound tail probabilities with Markov's and Chebyshev's inequalities, derive a Chernoff bound by optimising over the MGF, state Hoeffding's and Bernstein's inequalities for averages of bounded variables, combine many bounds with the union bound, explain why the best of k models looks better on a shared test set than it is, size an evaluation set for a target error and confidence, and use Jensen's inequality to compare E[f(X)] with f(E[X]).

**Origin.** Markov's inequality is from Andrey Markov's 1884 thesis; Chebyshev published his inequality in 1867 (Bienaymé had it in 1853). The exponential bound is [Chernoff 1952](#references) (Chernoff credited the idea to Herman Rubin). [Hoeffding 1963](#references) gave the bound for bounded variables that underpins PAC learning, bandits and A/B tests; Bernstein's inequality is from the 1920s. Jensen's inequality is [Jensen 1906](#references). The chapter follows [Blitzstein and Hwang 2019](#references), chapter 10, and [Vershynin 2018](#references), chapter 2, and checks every bound against simulation.

## Why this matters

The central limit theorem says a test-set accuracy is roughly normal, but it does not say how roughly, and it says nothing about the worst of many quantities at once. Concentration inequalities give guarantees that hold for every n, not just in the limit: how many labelled examples an evaluation needs, why picking the best of a hundred prompts on one test set overstates its accuracy, why a bandit's upper confidence bound has the form it has ([11.1](../../11-reinforcement-learning/01-bandits/README.md)), and why a hypothesis class generalises ([7.1](../../07-statistical-learning-theory/01-pac-learning/README.md)). Jensen's inequality is behind the ELBO of variational inference, the bias of log-averaged metrics and the fact that averaging models never does worse under convex losses.

## Intuition

A random variable cannot put much probability far from its mean without paying for it in some moment. Markov pays with the mean, Chebyshev with the variance, Chernoff with the whole MGF, so each knows more and bounds more tightly. Averages of independent bounded variables have an MGF that behaves like a Gaussian's, so their tails fall off like exp(−n ε²): doubling the sample does far more than halve the chance of a large error. When you need many statements to hold at once, add their failure probabilities.

```mermaid
flowchart TD
  know([What do you know about X?]):::client --> m1{"Moment information"}
  m1 -->|"only X ≥ 0 and its mean"| markov[Markov: P X ≥ a ≤ E X / a]:::service
  m1 -->|"the variance"| cheb[Chebyshev: P deviation ≥ c ≤ Var / c²]:::service
  m1 -->|"the MGF"| chern[Chernoff: min over t of e^−ta M t]:::service
  m1 -->|"average of n bounded i.i.d."| hoef[Hoeffding: 2 e^−2nε²<br/>Bernstein if variance small]:::service
  hoef --> union[Union bound: k statements,<br/>failure ≤ k δ]:::data
  union --> size[Sample size:<br/>n ≈ log 2k/δ / 2ε²]:::data
  cheb -->|"polynomial tail: loose for large c"| loose[Needs far more data<br/>than exponential bounds]:::risk
  union -->|"select best of k, report its score"| optim[Winner's score is biased upward]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

The more you know about a variable, the tighter the bound; the union bound and sample-size formulas turn the bounds into decisions.

## The idea, precisely

**Markov.** For $X \ge 0$ and $a > 0$: $P(X \ge a) \le E[X]/a$. Proof: $a\,1\{X \ge a\} \le X$; take expectations.

**Chebyshev.** Apply Markov to $(X - \mu)^2$: $P(|X - \mu| \ge c) \le \operatorname{Var}(X)/c^2$.

**Chernoff.** Apply Markov to $e^{tX}$ for any $t > 0$: $P(X \ge a) \le e^{-ta} M_X(t)$, then minimise over $t$. For sums of independent variables the MGF factorises, which is what makes the bound exponential in $n$.

**Hoeffding.** If $X_1, \dots, X_n$ are independent with $X_i \in [a, b]$ and $\bar X$ is their mean, then $P(|\bar X - E\bar X| \ge \varepsilon) \le 2\exp(-2n\varepsilon^2/(b-a)^2)$. The key lemma: a variable in $[a, b]$ has $\log E e^{t(X - EX)} \le t^2 (b-a)^2/8$, the log-MGF of a Gaussian with variance $(b-a)^2/4$ ("sub-Gaussian").

**Bernstein.** If also $|X_i - \mu| \le B$ and $\operatorname{Var}(X_i) = \sigma^2$: $P(|\bar X - \mu| \ge \varepsilon) \le 2\exp\!\big(-n\varepsilon^2 / (2\sigma^2 + 2B\varepsilon/3)\big)$. When $\sigma^2$ is much smaller than the range, this is far tighter than Hoeffding.

**Union bound.** $P(\bigcup_j A_j) \le \sum_j P(A_j)$. With $k$ Hoeffding statements each failing with probability $\delta/k$, all hold with probability $\ge 1 - \delta$ at radius $\varepsilon = \sqrt{\log(2k/\delta)/(2n)}$: the price of $k$ comparisons is only $\log k$.

**Sample size.** Inverting Hoeffding: $n \ge \log(2/\delta)/(2\varepsilon^2)$ guarantees error below $\varepsilon$ with confidence $1 - \delta$ for any $[0, 1]$ metric.

**Jensen.** For convex $f$, $f(E[X]) \le E[f(X)]$; for concave $f$ the inequality reverses. Example: $E[\log X] \le \log E[X]$, which gives the evidence lower bound $\log p(x) \ge E_q[\log p(x, z) - \log q(z)]$ ([7.9](../../07-statistical-learning-theory/09-variational-inference/README.md)).

## Build it

The code is in [`src/tail_bounds.py`](src/tail_bounds.py).

### Step 1: Markov and Chebyshev against the truth

For an Exponential(1) variable (mean 1, variance 1), compare each bound with the simulated tail.

```python
import numpy as np
from tail_bounds import *

rng = np.random.default_rng(0)
x = rng.exponential(1.0, 1_000_000)
for a in [2, 4, 8]:
    print(f"a={a}: Markov {markov_bound(1, a):.3f}  Chebyshev {chebyshev_bound(1, a - 1):.4f}  "
          f"simulated {np.mean(x >= a):.5f}  exact {np.exp(-a):.5f}")
```

Expected output:

```text
a=2: Markov 0.500  Chebyshev 1.0000  simulated 0.13526  exact 0.13534
a=4: Markov 0.250  Chebyshev 0.1111  simulated 0.01835  exact 0.01832
a=8: Markov 0.125  Chebyshev 0.0204  simulated 0.00036  exact 0.00034
```

Both bounds are true but loose: the exact tail falls exponentially, Markov like 1/a and Chebyshev like 1/a². They are useful precisely because they need almost no assumptions.

### Step 2: Chernoff by optimising over t

For 100 fair coin flips, bound P(heads ≥ a) with Chebyshev and with Chernoff (minimising over t), and compare with the exact binomial tail.

```python
from scipy import stats

n, p = 100, 0.5
for a in [60, 70, 80]:
    ch, t = chernoff_bound(binomial_log_mgf(n, p), a)
    print(f"P(X >= {a}): Chebyshev {chebyshev_bound(25, a - 50):.4f}  Chernoff {ch:.2e} (t={t:.2f})  "
          f"exact {stats.binom.sf(a - 1, n, p):.2e}")
```

Expected output:

```text
P(X >= 60): Chebyshev 0.2500  Chernoff 1.34e-01 (t=0.41)  exact 2.84e-02
P(X >= 70): Chebyshev 0.0625  Chernoff 2.67e-04 (t=0.85)  exact 3.93e-05
P(X >= 80): Chebyshev 0.0278  Chernoff 4.26e-09 (t=1.39)  exact 5.58e-10
```

Chebyshev decays polynomially and is useless far out; Chernoff is exponential and stays within a small factor of the truth on the log scale. The optimal t grows as a moves further into the tail.

### Step 3: Hoeffding and Bernstein for an average

A model with true accuracy 0.9 is scored on n examples. How often is the measured accuracy off by ε or more? Compare simulation with Hoeffding (needs only the range), Bernstein (also uses the variance 0.09) and Chebyshev.

```python
for n in [100, 1000]:
    for eps in [0.05, 0.1]:
        sim = deviation_rate(0.9, n, eps, trials=20000)
        print(f"n={n:4d} eps={eps}: simulated {sim:.4f}  Hoeffding {hoeffding_bound(n, eps):.2e}  "
              f"Bernstein {bernstein_bound(n, eps, 0.09, 0.9):.2e}  Chebyshev {chebyshev_bound(0.09 / n, eps):.3f}")
```

Expected output:

```text
n= 100 eps=0.05: simulated 0.1288  Hoeffding 1.00e+00  Bernstein 6.08e-01  Chebyshev 0.360
n= 100 eps=0.1: simulated 0.0018  Hoeffding 2.71e-01  Bernstein 3.10e-02  Chebyshev 0.090
n=1000 eps=0.05: simulated 0.0000  Hoeffding 1.35e-02  Bernstein 1.35e-05  Chebyshev 0.036
n=1000 eps=0.1: simulated 0.0000  Hoeffding 4.12e-09  Bernstein 1.60e-18  Chebyshev 0.009
```

At n = 100, ε = 0.05 Hoeffding is vacuous (it caps at 1) because it assumes the worst variance, 0.25; Bernstein uses the real variance 0.09 and gives a usable number. Every exponential bound collapses quickly as n grows, while Chebyshev shrinks only like 1/n.

### Step 4: the union bound and the winner's curse

k models all have true accuracy 0.7 and are scored on the same 500 test examples (independent errors, for simplicity). Pick the best and report its score: how optimistic is it? And how often is any model off by more than the union-bound radius?

```python
for k in [1, 10, 100, 1000]:
    optimism, fail = best_of_k_gap(k, n=500)
    print(f"k={k:4d}: best score overstates truth by {optimism:+.3f}  "
          f"radius {hoeffding_radius(500, 0.05, k):.3f}  P(any model outside radius) {fail:.4f}")
```

Expected output:

```text
k=   1: best score overstates truth by +0.001  radius 0.061  P(any model outside radius) 0.0035
k=  10: best score overstates truth by +0.031  radius 0.077  P(any model outside radius) 0.0025
k= 100: best score overstates truth by +0.051  radius 0.091  P(any model outside radius) 0.0000
k=1000: best score overstates truth by +0.065  radius 0.103  P(any model outside radius) 0.0020
```

Selecting the best of k on one test set inflates its score by several points even though all the models are equal. The union-bound radius grows only like √log k and always covers the inflation, with a failure rate far below the 5% promised, because the union bound is conservative. This is why a test set used for selection must be followed by a fresh one.

### Step 5: how big should an evaluation set be?

Examples needed for a [0, 1] metric to be within ±2 points with 95% confidence, for one model and for 20 models compared at once.

```python
for method in ["hoeffding", "chebyshev", "normal"]:
    print(f"{method:9s}: 1 model {sample_size(0.02, 0.05, method):6d}   20 models {sample_size(0.02, 0.05, method, k=20):6d}")
print("Jensen: E[log X] - log E[X] for Exp(1):", round(jensen_gap(np.log, rng.exponential(1, 100_000)), 3),
      "  E[X^2] - (E X)^2 for N(0,1):", round(jensen_gap(np.square, rng.normal(0, 1, 100_000)), 3))
```

Expected output:

```text
hoeffding: 1 model   4612   20 models   8356
chebyshev: 1 model  12500   20 models 250000
normal   : 1 model   2401   20 models   5713
Jensen: E[log X] - log E[X] for Exp(1): -0.577   E[X^2] - (E X)^2 for N(0,1): 0.993
```

The normal approximation is the cheapest but only asymptotic; Hoeffding costs about twice as much and holds for every n; Chebyshev's guarantee is honest but very expensive, and becomes ruinous for many comparisons because it pays 1/δ instead of log(1/δ). The Jensen gaps have the predicted signs: negative for the concave log (it equals minus Euler's constant, −0.577), positive for the convex square (it is the variance).

## Use it

For a real report, compare an exact binomial (Clopper-Pearson) interval from SciPy with the Hoeffding radius for the same data.

```python
res = stats.binomtest(420, 500)
ci = res.proportion_ci(confidence_level=0.95, method="exact")
print(f"accuracy 0.840, exact 95% CI [{ci.low:.3f}, {ci.high:.3f}], Hoeffding ±{hoeffding_radius(500, 0.05):.3f}")
```

Expected output:

```text
accuracy 0.840, exact 95% CI [0.805, 0.871], Hoeffding ±0.061
```

The exact interval is narrower because it uses the binomial distribution itself; Hoeffding is the distribution-free fallback for metrics that are bounded but not binomial, such as a mean score in [0, 1] from an LLM judge.

## Common mistakes

- **Using Markov on a variable that can be negative.** Markov needs X ≥ 0; shift or square first.
- **Treating Hoeffding as tight.** It assumes the worst-case variance for the range; when the variance is small, use Bernstein or an empirical-Bernstein bound.
- **Forgetting the union bound when you compare many things.** A per-model 95% interval does not give 95% that all models are inside; divide δ by k.
- **Reporting the selected model's score from the selection set.** Its expected score is biased upward (step 4); hold out a final test set.
- **Assuming independence where there is none.** Hoeffding needs independent examples; near-duplicates or examples from the same user shrink the effective n.
- **Reading Jensen backwards.** For concave f (log, square root), f(E X) ≥ E f(X).

## Summary

- Markov: P(X ≥ a) ≤ E X / a. Chebyshev: P(|X − μ| ≥ c) ≤ Var / c². Chernoff: minimise e^{−ta} M(t) over t.
- Hoeffding: the mean of n independent [a, b] variables deviates by ε with probability at most 2 exp(−2nε²/(b − a)²); Bernstein improves it when the variance is small.
- The union bound adds failure probabilities; k comparisons cost only a log k factor in the sample size.
- Sample size for ±ε with confidence 1 − δ: about log(2/δ)/(2ε²) by Hoeffding.
- Jensen: f(E X) ≤ E f(X) for convex f.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Chebyshev, P. L. (1867). Des valeurs moyennes. *Journal de Mathématiques Pures et Appliquées*, 12, 177-184.
- Jensen, J. L. W. V. (1906). Sur les fonctions convexes et les inégalités entre les valeurs moyennes. *Acta Mathematica*, 30, 175-193.
- Chernoff, H. (1952). A measure of asymptotic efficiency for tests of a hypothesis based on the sum of observations. *Annals of Mathematical Statistics*, 23(4), 493-507.
- Hoeffding, W. (1963). Probability inequalities for sums of bounded random variables. *Journal of the American Statistical Association*, 58(301), 13-30.
- Blitzstein, J. K., Hwang, J. (2019). *Introduction to Probability*, 2nd ed. CRC Press. Chapter 10 (inequalities and limit theorems). https://projects.iq.harvard.edu/stat110
- Vershynin, R. (2018). *High-Dimensional Probability*. Cambridge University Press. Chapter 2. https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html
- Boucheron, S., Lugosi, G., Massart, P. (2013). *Concentration Inequalities: A Nonasymptotic Theory of Independence*. Oxford University Press.
