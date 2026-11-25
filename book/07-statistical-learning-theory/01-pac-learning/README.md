# 7.1 PAC learning

> Track: **Deep** · Time: ~75 min · Prerequisites: [6.1 What learning from data means](../../06-classical-ml/01-what-is-learning/README.md), [3.1 Probability basics](../../03-probability-and-statistics/01-probability-basics/README.md), [3.7 Law of large numbers and the central limit theorem](../../03-probability-and-statistics/07-lln-and-clt/README.md)
>
> You will be able to: state the PAC definition precisely, prove the sample-complexity bound for a finite hypothesis class in the realizable and agnostic cases, compute how many examples a bound asks for, and check the bound against a simulation.

**Origin.** Leslie Valiant defined "probably approximately correct" learning in 1984 ([Valiant 1984](#references)). The bound m ≥ (ln|H| + ln(1/δ))/ε for consistent learners over a finite class appears in [Blumer et al. 1987](#references); the agnostic version rests on Hoeffding's 1963 inequality ([Hoeffding 1963](#references)). The modern textbook treatment followed here is [Shalev-Shwartz and Ben-David 2014](#references), chapters 2 to 4.

## Why this matters

You train a model, it scores 99% on the training set, and you ship it. How sure can you be that it does well on new data, and how much data would have made you sure? Cross-validation answers this empirically for one model and one dataset. PAC learning answers it in advance, for every model in a class at once, and it tells you what drives the answer: the size (more generally, the capacity) of the class you search, the accuracy ε you ask for, and the confidence 1 − δ you want. It is also the cleanest way to see why searching a huge class with little data overfits: the bound grows with ln|H|.

## Intuition

Suppose a spam filter must pick one rule from a list of 1,000 candidate rules, and exactly one rule in the list is perfect. You look at m emails and keep any rule that makes no mistake on them.

A rule that is wrong on more than 5% of all emails is "bad". One bad rule survives one random email with probability at most 0.95, and survives m independent emails with probability at most 0.95^m. With m = 200 that is about 3.5 × 10⁻⁵. There are at most 1,000 bad rules, so the chance that *any* bad rule survives is at most 1,000 × 3.5 × 10⁻⁵ ≈ 0.035. So with 200 emails, whatever perfect-looking rule you keep is, with probability at least 96.5%, wrong on at most 5% of future emails.

That is the whole argument: one bad hypothesis rarely fits the data; a union bound pays for checking all of them. "Probably" is the 1 − δ, "approximately correct" is the ε.

## The idea, precisely

**Setup.** Inputs x come from a domain X. An unknown distribution D over X × {0, 1} generates i.i.d. labelled examples. A training set is S = ((x₁, y₁), ..., (x_m, y_m)) drawn from D^m. A *hypothesis class* H is a set of functions h: X → {0, 1}.

- **True risk** (generalization error): L_D(h) = P_{(x,y)~D}[h(x) ≠ y].
- **Empirical risk** (training error): L_S(h) = (1/m) · #{i : h(xᵢ) ≠ yᵢ}.
- **Empirical risk minimization (ERM)**: output any h_S ∈ argmin_{h ∈ H} L_S(h).
- **Realizable assumption**: some h* ∈ H has L_D(h*) = 0. Then every ERM output has L_S(h_S) = 0 and is called *consistent*.

**Definition (PAC learnable, realizable case).** H is PAC learnable if there is a function m_H: (0, 1)² → ℕ and an algorithm A such that for every ε, δ ∈ (0, 1), every distribution over X, and every labelling function in H (realizable), when A runs on m ≥ m_H(ε, δ) i.i.d. examples it returns h with

```text
P_{S ~ D^m} [ L_D(A(S)) <= eps ]  >=  1 - delta.
```

ε is the accuracy, δ the confidence parameter, and the smallest valid m_H is the *sample complexity*. Note what is quantified: the guarantee holds for *every* distribution, which is what makes it distribution-free.

**Definition (agnostic PAC learnable).** Drop the realizable assumption; labels may be noisy and no h may be perfect. Ask instead for

```text
P_{S ~ D^m} [ L_D(A(S)) <= min_{h in H} L_D(h) + eps ]  >=  1 - delta.
```

You are competing with the best hypothesis in the class, not with perfection.

### Theorem 1 (finite class, realizable)

Let H be finite, assume realizability, and let ε, δ ∈ (0, 1). If

```text
m  >=  ( ln|H| + ln(1/delta) ) / eps
```

then with probability at least 1 − δ over S ~ D^m, **every** consistent h ∈ H (in particular every ERM output) has L_D(h) ≤ ε.

**Proof.** Call h *bad* if L_D(h) > ε, and let H_B be the set of bad hypotheses. A fixed bad h labels a random example correctly with probability 1 − L_D(h) < 1 − ε. The examples are independent, so

```text
P[ L_S(h) = 0 ]  <  (1 - eps)^m  <=  exp(-eps * m)        (using 1 - u <= e^(-u))
```

The failure event "some consistent hypothesis is bad" is the union over h ∈ H_B of the events {L_S(h) = 0}. The union bound P(A₁ ∪ ... ∪ A_k) ≤ Σ P(Aᵢ) gives

```text
P[ exists h in H_B with L_S(h) = 0 ]  <=  |H_B| exp(-eps m)  <=  |H| exp(-eps m).
```

Setting |H| e^(−εm) ≤ δ and solving for m gives the theorem. ∎

Three things to read off the bound: it grows only *logarithmically* with |H| (doubling the class adds ln 2/ε examples), linearly in 1/ε, and logarithmically in 1/δ (high confidence is cheap).

### Theorem 2 (finite class, agnostic)

Let H be finite and the loss be 0-1. If

```text
m  >=  2 ln(2|H| / delta) / eps^2
```

then with probability at least 1 − δ, the ERM output h_S satisfies L_D(h_S) ≤ min_{h ∈ H} L_D(h) + ε.

The key tool is **Hoeffding's inequality**: if Z₁, ..., Z_m are i.i.d. with values in [0, 1] and mean μ, then for every t > 0

```text
P[ | (1/m) sum Z_i  -  mu |  >  t ]  <=  2 exp(-2 m t^2).
```

**Proof sketch.** For a fixed h, the losses Zᵢ = 1[h(xᵢ) ≠ yᵢ] are i.i.d. in {0, 1} with mean L_D(h), so P[|L_S(h) − L_D(h)| > ε/2] ≤ 2 exp(−mε²/2). A union bound over H shows that with probability at least 1 − 2|H| exp(−mε²/2), the sample is *ε/2-representative*: |L_S(h) − L_D(h)| ≤ ε/2 for every h ∈ H at once (this is called **uniform convergence**). On that event, for h* = argmin L_D,

```text
L_D(h_S) <= L_S(h_S) + eps/2 <= L_S(h*) + eps/2 <= L_D(h*) + eps.
```

The middle step is the definition of ERM. Setting 2|H| exp(−mε²/2) ≤ δ gives the stated m. ∎

The price of noise is the jump from 1/ε to 1/ε²: with ε = 0.01 that is a factor of 100 more data.

### What the theorems do not say

- They are **upper bounds** on how much data suffices, for the worst distribution. On a friendly distribution far less data may do.
- They are about the **class**, not the training algorithm's cleverness. Any ERM gets the guarantee, even one that picks the worst-generalizing consistent hypothesis.
- ln|H| is a crude measure of capacity. Thresholds on the real line form an infinite class that is still learnable; [7.2 VC dimension](../02-vc-dimension-and-generalization/README.md) replaces ln|H| with the VC dimension.
- There is no universal learner: the **no-free-lunch theorem** ([Shalev-Shwartz and Ben-David 2014](#references), chapter 5) says that for any algorithm there is a distribution where it fails while another algorithm succeeds. Restricting to a class H is the prior knowledge that makes learning possible.

## Build it

We test the theorems on a class small enough to compute exactly. X = [0, 1] with x uniform, and H is 1,001 thresholds on a grid:

```text
h_t(x) = 1[x >= t],   t in {0, 0.001, 0.002, ..., 1}.
```

If the target is h_{t*}, then h_t is wrong exactly on the points between t and t*, so L_D(h_t) = |t − t*|. If each label is flipped with probability η, L_D(h_t) = η + (1 − 2η)|t − t*|. Knowing the true risk exactly lets us measure failures directly. The code is in [`src/pac_learning.py`](src/pac_learning.py).

### Step 1: what the bounds ask for

```python
import math


def realizable_sample_size(h_size, eps, delta):
    return math.ceil((math.log(h_size) + math.log(1 / delta)) / eps)


def agnostic_sample_size(h_size, eps, delta):
    return math.ceil(2 * math.log(2 * h_size / delta) / eps**2)


for eps in [0.1, 0.05, 0.01]:
    print(f"eps={eps:<5} realizable m={realizable_sample_size(1001, eps, 0.05):>5}"
          f"   agnostic m={agnostic_sample_size(1001, eps, 0.05):>7}")
```

Expected output:

```text
eps=0.1   realizable m=  100   agnostic m=   2120
eps=0.05  realizable m=  199   agnostic m=   8479
eps=0.01  realizable m=  991   agnostic m= 211953
```

Halving ε doubles the realizable m but quadruples the agnostic m.

### Step 2: ERM for thresholds

Computing the training error of all 1,001 thresholds by a double loop costs O(m·k). Sorting the points once and counting is faster: h_t errs on every point left of t labelled 1 and every point right of t labelled 0, and both counts are prefix sums.

```python
import numpy as np
from pac_learning import empirical_errors, sample_thresholds, threshold_grid

grid = threshold_grid(1000)
rng = np.random.default_rng(0)
x, y = sample_thresholds(8, t_star=0.5, rng=rng)
for xi, yi in sorted(zip(x, y)):
    print(f"x={xi:.4f}  y={yi}")

emp = empirical_errors(x, y, grid)
consistent = grid[emp == 0]
print(f"{len(consistent)} consistent thresholds, from {consistent.min():.3f} to {consistent.max():.3f}")
```

Expected output:

```text
x=0.0165  y=0
x=0.0410  y=0
x=0.2698  y=0
x=0.6066  y=1
x=0.6370  y=1
x=0.7295  y=1
x=0.8133  y=1
x=0.9128  y=1
```

```text
337 consistent thresholds, from 0.270 to 0.606
```

Every threshold between the largest negative point and the smallest positive point fits the data perfectly. The worst of them, t = 0.270, has true error 0.230. Theorem 1 must cover this worst choice too, so our simulated learner deliberately picks it (`rule="worst"` in `erm`).

### Step 3: realizable case, simulation against the bound

For each m we draw 2,000 training sets, run the adversarial ERM, and count how often its true error exceeds ε = 0.05. We print three numbers: the simulated failure rate, the exact failure probability for this setup (derived in `exact_worst_failure`: the left-side failure happens exactly when no sample lands in the gap between t* and the nearest bad threshold, and likewise on the right), and the union-bound guarantee |H| e^(−εm).

```python
from pac_learning import exact_worst_failure, failure_rate, realizable_failure_bound

print(f"{'m':>4} {'simulated':>10} {'exact':>10} {'bound':>10}")
for m in [20, 50, 100, 199]:
    sim = failure_rate(m, eps=0.05, k=1000, t_star=0.5, trials=2000, seed=1)
    exact = exact_worst_failure(m, eps=0.05, k=1000, t_star=0.5)
    bound = realizable_failure_bound(1001, 0.05, m)
    print(f"{m:>4} {sim:>10.4f} {exact:>10.4f} {bound:>10.4f}")
```

Expected output:

```text
   m  simulated      exact      bound
  20     0.6030     0.5906   368.2473
  50     0.1400     0.1451    82.1671
 100     0.0090     0.0112     6.7447
 199     0.0000     0.0001     0.0478
```

The simulation agrees with the exact column to within sampling noise (the standard error at 2,000 trials is at most about 0.011). At m = 199, the sample size Theorem 1 demands for δ = 0.05, the true failure probability is about 7 × 10⁻⁵, roughly 700 times below δ. The bound is valid and loose. The looseness has a source: ln|H| = ln 1001 ≈ 6.9 treats the 1,001 thresholds as unrelated, yet they are nested and fail together. The exact answer behaves like 2e^(−εm), as if |H| were 2. The VC dimension in [7.2](../02-vc-dimension-and-generalization/README.md) captures exactly this.

### Step 4: agnostic case

Now flip each label with probability η = 0.1. No threshold is perfect; the best has true error 0.1. We ask for excess error at most ε = 0.1 with δ = 0.05, for which Theorem 2 demands m = 2,120.

```python
print(f"{'m':>5} {'P(excess error > 0.1)':>22}")
for m in [10, 25, 50, 100, 2120]:
    rate = failure_rate(m, eps=0.1, k=1000, t_star=0.5, trials=1000, seed=3, noise=0.1)
    print(f"{m:>5} {rate:>22.3f}")
```

Expected output:

```text
    m  P(excess error > 0.1)
   10                  0.593
   25                  0.200
   50                  0.025
  100                  0.000
 2120                  0.000
```

Already at m = 50 the failure rate is below δ, about 40 times less data than the bound asks for. Again the bound is safe, not tight.

### Step 5: Hoeffding's inequality

Both proofs rely on a concentration inequality, so check the one the agnostic proof uses: the mean of m = 100 Bernoulli(0.3) draws.

```python
from pac_learning import hoeffding_bound

rng = np.random.default_rng(1)
m, p = 100, 0.3
means = rng.binomial(m, p, size=100_000) / m
for t in [0.05, 0.10, 0.15]:
    observed = np.mean(np.abs(means - p) > t)
    print(f"t={t:.2f}  observed={observed:.5f}  Hoeffding bound={hoeffding_bound(m, t):.5f}")
```

Expected output:

```text
t=0.05  observed=0.23039  Hoeffding bound=1.21306
t=0.10  observed=0.02985  Hoeffding bound=0.27067
t=0.15  observed=0.00123  Hoeffding bound=0.02222
```

The bound holds at every t. At t = 0.05 it is above 1 and says nothing; at larger t it is within a factor of about 10 to 20 of the truth. Hoeffding uses only the range [0, 1], not the variance, which is why it is loose for p far from 1/2.

## Use it

Learning theory has no "library call" the way kernel ridge regression does; its practical use is reading numbers off bounds and recognising when a result is a sample-complexity statement. Two everyday uses:

**Sizing a held-out test set.** A test set is a finite class of one hypothesis (your trained model), so Hoeffding with |H| = 1 gives the width of a guaranteed interval. The helper below asks how large the test set must be for the test error to be within t of the true error with 95% confidence, and compares it with the usual normal-approximation interval from [3.10 Confidence intervals](../../03-probability-and-statistics/10-confidence-intervals/README.md), which uses the variance and is smaller but only approximately valid.

```python
from scipy import stats

def hoeffding_test_size(t, delta):
    return math.ceil(math.log(2 / delta) / (2 * t**2))

for t in [0.05, 0.02, 0.01]:
    m_h = hoeffding_test_size(t, 0.05)
    z = stats.norm.ppf(0.975)
    m_clt = math.ceil(z**2 * 0.1 * 0.9 / t**2)     # if the error rate is about 10%
    print(f"half-width {t:.2f}: Hoeffding m={m_h:>6}, normal approx (p=0.1) m={m_clt:>5}")
```

Expected output:

```text
half-width 0.05: Hoeffding m=   738, normal approx (p=0.1) m=  139
half-width 0.02: Hoeffding m=  4612, normal approx (p=0.1) m=  865
half-width 0.01: Hoeffding m= 18445, normal approx (p=0.1) m= 3458
```

**Why you must not reuse the test set.** If you evaluate 1,000 models on the same test set and report the best, the honest guarantee is the finite-class bound with |H| = 1,000, not |H| = 1: the half-width grows by a factor of sqrt(ln(2000/δ)/ln(2/δ)). That is the quantitative reason for keeping a final test set untouched during tuning ([6.7 Cross-validation and tuning](../../06-classical-ml/07-cross-validation-and-tuning/README.md)).

```python
ratio = math.sqrt(math.log(2 * 1000 / 0.05) / math.log(2 / 0.05))
print(f"interval is {ratio:.2f}x wider after choosing among 1000 models")
```

Expected output:

```text
interval is 1.69x wider after choosing among 1000 models
```

## Common mistakes

- **Reading the bound as a prediction.** m = 199 does not mean you need 199 examples; it means 199 always suffice for this class. The simulation needed far fewer. Use bounds for scaling laws (how m moves with ε, δ, |H|), not exact budgets.
- **Forgetting the union bound.** "Each model's test error is within 2% with 95% confidence" does not make the *selected best* model's error within 2%. Selection over many hypotheses costs ln|H|.
- **Mixing up ε and δ.** ε is how wrong the hypothesis may be; δ is how often the whole procedure may fail because the sample was unlucky. Halving δ costs ln 2/ε more examples; halving ε doubles (realizable) or quadruples (agnostic) m.
- **Applying the realizable bound to noisy data.** With label noise there is no consistent hypothesis, the 1/ε rate is unavailable, and the right bound is the agnostic 1/ε² one.
- **Thinking an infinite class is unlearnable.** ln|H| is infinite for real-valued thresholds, but the class is learnable. Finite |H| is sufficient, not necessary.

## Summary

- PAC: with probability at least 1 − δ over the sample, the learned h has error at most ε (realizable) or at most min_H L_D + ε (agnostic), for every distribution.
- Finite H, realizable: m ≥ (ln|H| + ln(1/δ))/ε suffices. Proof: a bad h survives m examples with probability at most e^(−εm); union bound over H.
- Finite H, agnostic: m ≥ 2 ln(2|H|/δ)/ε² suffices. Proof: Hoeffding plus a union bound gives uniform convergence, then ERM is within ε of the best.
- Data grows with ln|H|, 1/ε (or 1/ε² with noise) and ln(1/δ).
- Bounds are worst-case and usually loose; simulation on thresholds shows true failure rates hundreds of times below δ.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Valiant, L. G. (1984). A theory of the learnable. *Communications of the ACM*, 27(11), 1134–1142. https://doi.org/10.1145/1968.1972
- Blumer, A., Ehrenfeucht, A., Haussler, D., Warmuth, M. K. (1987). Occam's razor. *Information Processing Letters*, 24(6), 377–380. https://doi.org/10.1016/0020-0190(87)90114-1
- Hoeffding, W. (1963). Probability inequalities for sums of bounded random variables. *Journal of the American Statistical Association*, 58(301), 13–30. https://doi.org/10.1080/01621459.1963.10500830
- Shalev-Shwartz, S., Ben-David, S. (2014). *Understanding Machine Learning: From Theory to Algorithms*. Cambridge University Press. Chapters 2–5. https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 8.2 (empirical risk minimization). https://mml-book.com
