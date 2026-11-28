# 3.1 Probability basics

> Track: **Core** · Time: ~60 min · Prerequisites: [0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md), [1.5 Discrete math, sets, and logic](../../01-cs-foundations/05-discrete-math-and-logic/README.md)
>
> You will be able to: define sample spaces, events and the three axioms, compute exact probabilities by counting, estimate them by Monte Carlo simulation with an error bar, and solve the birthday problem both ways.

**Origin.** Probability as a mathematical subject is usually dated to the 1654 letters between Blaise Pascal and Pierre de Fermat about gambling questions put to Pascal by the Chevalier de Méré. Andrey Kolmogorov gave the subject its modern foundation, three axioms on top of set theory, in his 1933 monograph *Grundbegriffe der Wahrscheinlichkeitsrechnung* ([Kolmogorov 1933](#references)).

## Why this matters

A classifier that outputs "0.83" is making a probability statement. A train/test split, a mini-batch, dropout, a random weight initialisation and an A/B test are all random experiments. If you cannot say what the outcomes are and how likely each is, you cannot tell a real effect from a coincidence. A practical example: you give each of 100,000 records a random 32-bit ID. Is a collision likely? Most people guess "no, there are 4 billion IDs". The birthday problem in this chapter says a collision is more likely than not once you pass about 77,000 records.

## Intuition

Roll two fair dice, one red and one blue. Each die shows 1 to 6, so there are 6 × 6 = 36 ordered outcomes, all equally likely. "The total is 7" happens for (1,6), (2,5), (3,4), (4,3), (5,2), (6,1): 6 outcomes out of 36, so its probability is 6/36 = 1/6. "The total is 2" happens only for (1,1): 1/36.

| Total | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Outcomes | 1 | 2 | 3 | 4 | 5 | 6 | 5 | 4 | 3 | 2 | 1 |

Probability here is counting: favourable outcomes divided by all outcomes. When counting is too hard you can simulate: roll the dice a million times on a computer and record how often the event happens. The two methods should agree, and the size of the disagreement is itself predictable.

## The idea, precisely

**Sample space and events.** An experiment has a set of possible outcomes Ω (omega), the *sample space*. An *event* is a subset A ⊆ Ω. For two dice, Ω = {(1,1), (1,2), ..., (6,6)} and "total is 7" is the 6-element subset listed above. Set operations are logic: A ∪ B is "A or B", A ∩ B is "A and B", Aᶜ = Ω \ A is "not A". Events A and B are *disjoint* (mutually exclusive) if A ∩ B = ∅.

**Kolmogorov's axioms.** A probability P assigns a number to each event so that

```text
1. P(A) >= 0 for every event A
2. P(Ω) = 1
3. P(A1 ∪ A2 ∪ ...) = P(A1) + P(A2) + ...   whenever A1, A2, ... are pairwise disjoint
```

Everything else is derived. Three consequences you will use constantly:

- **Complement rule.** A and Aᶜ are disjoint and their union is Ω, so P(A) + P(Aᶜ) = 1, i.e. P(Aᶜ) = 1 − P(A). In particular P(∅) = 0.
- **Inclusion-exclusion.** Split A ∪ B into the disjoint pieces A and B \ A. Also B is the disjoint union of B \ A and A ∩ B. Then

  ```text
  P(A ∪ B) = P(A) + P(B \ A) = P(A) + P(B) − P(A ∩ B)
  ```

  For three events: P(A ∪ B ∪ C) = P(A) + P(B) + P(C) − P(A∩B) − P(A∩C) − P(B∩C) + P(A∩B∩C). In general you add single events, subtract pairs, add triples, and so on.
- **Union bound.** Since P(A ∩ B) ≥ 0, P(A ∪ B) ≤ P(A) + P(B), and by induction P(A1 ∪ ... ∪ An) ≤ Σ P(Ai). This crude bound is the workhorse of learning theory and of multiple-testing corrections.

**Equally likely outcomes.** If Ω is finite and every outcome has the same probability, then axiom 3 forces each outcome to have probability 1/|Ω|, and

```text
P(A) = |A| / |Ω|        (|A| = number of outcomes in A)
```

This only holds when outcomes really are equally likely. The 11 possible *totals* of two dice are not.

**Counting.** Three rules cover most problems:

- **Product rule.** k successive choices with n1, n2, ..., nk options give n1·n2·...·nk combined outcomes. Two dice: 6·6 = 36.
- **Permutations.** The number of ordered arrangements of k items chosen from n distinct items is n·(n−1)···(n−k+1) = n!/(n−k)!.
- **Combinations.** If order does not matter, each unordered set of k items was counted k! times, so the number of k-subsets is C(n, k) = n!/(k!(n−k)!), read "n choose k".

A worked case: the probability that a 5-card poker hand from a 52-card deck holds exactly 2 aces. All C(52, 5) = 2,598,960 hands are equally likely. To build a favourable hand, choose 2 of the 4 aces (C(4, 2) = 6 ways) and 3 of the 48 non-aces (C(48, 3) = 17,296 ways). So P = 6 · 17,296 / 2,598,960 = 103,776 / 2,598,960 ≈ 0.0399. This "choose from each group" pattern is the *hypergeometric* distribution.

**Monte Carlo estimation.** Simulate the experiment n times independently and let p̂ be the fraction of runs in which A happened. Chapter [3.7](../07-lln-and-clt/README.md) proves that p̂ → P(A) as n grows, and that p̂ typically misses by about

```text
standard error = sqrt(p(1 − p) / n)
```

So to halve the error you need four times as many runs. With n = 1,000,000 and p near 1/2 the standard error is 0.0005: three correct decimals, not six.

**What a probability means.** The axioms say how probabilities combine, not what they are. The *frequentist* reading is the long-run fraction of repetitions in which the event happens, which is what Monte Carlo measures. The *Bayesian* reading is a degree of belief, which is needed for one-off events such as "this patient has the disease". Both obey the same axioms; chapter [3.13](../13-bayesian-inference/README.md) returns to the difference.

## Build it

The functions live in [`src/probability_basics.py`](src/probability_basics.py). We build each one here so you can see how it works.

### Step 1: exact probability by enumeration

`Fraction` keeps answers exact, so 1/6 prints as 1/6 instead of 0.16666666666666666.

```python
import itertools
from fractions import Fraction


def dice_space(n_dice, sides=6):
    """All ordered outcomes of n fair dice."""
    return list(itertools.product(range(1, sides + 1), repeat=n_dice))


def prob_event(space, event):
    """P(event) = |A| / |Omega| for equally likely outcomes."""
    hits = sum(1 for w in space if event(w))
    return Fraction(hits, len(space))


two = dice_space(2)
print(len(two), "outcomes")
print("P(total = 7)      =", prob_event(two, lambda w: sum(w) == 7))
print("P(total = 2)      =", prob_event(two, lambda w: sum(w) == 2))
print("P(at least one 6) =", prob_event(two, lambda w: 6 in w))
```

Expected output:

```text
36 outcomes
P(total = 7)      = 1/6
P(total = 2)      = 1/36
P(at least one 6) = 11/36
```

Check the last one with the rules instead of counting. Let A = "red die is 6", B = "blue die is 6". Inclusion-exclusion gives 1/6 + 1/6 − 1/36 = 11/36. The tempting answer 1/6 + 1/6 = 12/36 counts (6, 6) twice.

The same rule for any number of events is `union_prob` in [`src/probability_basics.py`](src/probability_basics.py) (exercise 1 uses it). It takes a dict whose keys are `frozenset`s of event labels and whose values are the probability of that intersection, for example `{frozenset("A"): pa, frozenset("B"): pb, frozenset("AB"): pab}`, and adds and subtracts them with alternating signs.

### Step 2: the same answers by simulation

Now roll the dice on a computer. `rng.integers(1, 7, size=(n, 2))` draws n rows of two dice; the upper limit 7 is excluded.

```python
import math

import numpy as np


def monte_carlo_prob(sample, event, n, seed=0):
    """Return (estimate, standard error) of P(event) from n simulated outcomes."""
    rng = np.random.default_rng(seed)
    hits = np.asarray(event(sample(rng, n)), dtype=bool)
    p = hits.mean()
    return float(p), float(math.sqrt(p * (1 - p) / n))


roll_two = lambda rng, n: rng.integers(1, 7, size=(n, 2))
for n in [100, 10_000, 1_000_000]:
    p, se = monte_carlo_prob(roll_two, lambda w: w.sum(axis=1) == 7, n, seed=42)
    print(f"n={n:>9,}  estimate={p:.4f}  +/- {se:.4f}   error={p - 1/6:+.4f}")
```

Expected output:

```text
n=      100  estimate=0.1700  +/- 0.0376   error=+0.0033
n=   10,000  estimate=0.1645  +/- 0.0037   error=-0.0022
n=1,000,000  estimate=0.1667  +/- 0.0004   error=+0.0001
```

In every row the actual error is no bigger than about one standard error, and the standard error shrinks tenfold for each hundredfold increase in n. A simulation result without its error bar is only half an answer.

### Step 3: counting with combinations

Counting subsets one by one is hopeless for 2.6 million poker hands, so we implement C(n, k) directly. Multiplying and dividing in the order below keeps every intermediate value an integer: after step i the running value is C(n − k + i, i).

```python
def n_choose_k(n, k):
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    out = 1
    for i in range(1, k + 1):
        out = out * (n - k + i) // i
    return out


def hypergeom_prob(k, population, successes, draws):
    """P(exactly k successes) drawing without replacement."""
    return Fraction(n_choose_k(successes, k) * n_choose_k(population - successes, draws - k),
                    n_choose_k(population, draws))


print("hands:", n_choose_k(52, 5))
p2 = hypergeom_prob(2, population=52, successes=4, draws=5)
print("P(exactly 2 aces) =", p2, "=", round(float(p2), 6))
total = sum(hypergeom_prob(k, 52, 4, 5) for k in range(5))
print("sum over k = 0..4:", total)
```

Expected output:

```text
hands: 2598960
P(exactly 2 aces) = 2162/54145 = 0.03993
sum over k = 0..4: 1
```

`Fraction` reduced 103,776/2,598,960 to lowest terms. The probabilities of 0, 1, 2, 3, 4 aces sum to exactly 1, as axiom 2 demands: the five events are disjoint and one of them must happen.

### Step 4: de Méré's dice problem

The Chevalier de Méré's question to Pascal: is it more likely to get at least one 6 in 4 rolls of one die, or at least one double 6 in 24 rolls of two dice? Gamblers' folk reasoning said both should be the same, because 4/6 = 24/36. The complement rule settles it. Rolls do not influence each other, so the chance that *none* of n rolls succeeds is the product (1 − p)ⁿ (chapter [3.2](../02-conditional-probability-and-bayes/README.md) makes "independent" precise), and

```text
P(at least one success in n tries) = 1 − (1 − p)ⁿ
```

```python
def at_least_one(p, n):
    return 1 - (1 - p) ** n


print(f"one 6 in 4 rolls:          {at_least_one(1/6, 4):.4f}")
print(f"double 6 in 24 rolls:      {at_least_one(1/36, 24):.4f}")

rng = np.random.default_rng(4)
four = rng.integers(1, 7, size=(200_000, 4))
print(f"simulated, one 6:          {(four == 6).any(axis=1).mean():.4f}")
pairs = rng.integers(1, 7, size=(200_000, 24, 2))
double6 = ((pairs[:, :, 0] == 6) & (pairs[:, :, 1] == 6)).any(axis=1)
print(f"simulated, double 6:       {double6.mean():.4f}")
```

Expected output:

```text
one 6 in 4 rolls:          0.5177
double 6 in 24 rolls:      0.4914
simulated, one 6:          0.5181
simulated, double 6:       0.4911
```

The first bet wins slightly more often than half the time and the second slightly less. With 200,000 runs the standard error is about 0.0011, so the simulation can tell 0.518 from 0.491 easily.

### Step 5: the birthday problem

How many people must be in a room before a shared birthday is more likely than not? Ignore leap years and assume all 365 days equally likely. Count the complement: the first person can have any birthday, the second must avoid one day, the third must avoid two, and so on.

```text
P(all k birthdays different) = (365/365) · (364/365) · ... · ((365 − k + 1)/365)
P(some shared birthday)      = 1 − that product
```

```python
def birthday_exact(k, days=365):
    if k > days:
        return Fraction(1)
    p_diff = Fraction(1)
    for i in range(k):
        p_diff *= Fraction(days - i, days)
    return 1 - p_diff


def birthday_simulate(k, n_trials, days=365, seed=0):
    rng = np.random.default_rng(seed)
    b = np.sort(rng.integers(0, days, size=(n_trials, k)), axis=1)
    return float((np.diff(b, axis=1) == 0).any(axis=1).mean())


for k in [10, 22, 23, 50, 70]:
    exact = float(birthday_exact(k))
    sim = birthday_simulate(k, 100_000, seed=k)
    print(f"k={k:>2}  exact={exact:.4f}  simulated={sim:.4f}")
```

Expected output:

```text
k=10  exact=0.1169  simulated=0.1150
k=22  exact=0.4757  simulated=0.4758
k=23  exact=0.5073  simulated=0.5096
k=50  exact=0.9704  simulated=0.9710
k=70  exact=0.9992  simulated=0.9991
```

Twenty-three people suffice. Intuition fails because it counts *people* when it should count *pairs*: 23 people form C(23, 2) = 253 pairs, and each pair matches with probability 1/365. The same structure explains the hash-collision question from the start of the chapter. With N equally likely IDs, a collision becomes more likely than not at about sqrt(2 · ln 2 · N) ≈ 1.18·sqrt(N) items, an approximation that follows from 1 − x ≈ e^(−x).

```python
def smallest_group_for(p_target, days=365):
    k, p_diff = 0, 1.0
    while 1 - p_diff < p_target:
        p_diff *= (days - k) / days
        k += 1
    return k


print("people for 50% birthday match:", smallest_group_for(0.5))
print("approximation for 365 days:   ", round(math.sqrt(2 * math.log(2) * 365), 1))
print("32-bit IDs for 50% collision: ", round(math.sqrt(2 * math.log(2) * 2**32)))
```

Expected output:

```text
people for 50% birthday match: 23
approximation for 365 days:    22.5
32-bit IDs for 50% collision:  77163
```

A related trap: the chance that someone among 22 *other* people shares *your* birthday is only 1 − (364/365)²² ≈ 0.059. Fixing one of the two people throws away almost all the pairs.

## Use it

Python and SciPy already have these counts and distributions. Check the from-scratch versions against them.

```python
from scipy import special, stats

print(n_choose_k(52, 5) == math.comb(52, 5) == special.comb(52, 5, exact=True))
print("math.perm(10, 3) =", math.perm(10, 3))

# scipy.stats.hypergeom(M=population, n=successes, N=draws)
aces = stats.hypergeom(M=52, n=4, N=5)
print(f"scipy P(2 aces) = {aces.pmf(2):.6f}, ours = {float(p2):.6f}")
print("ours == scipy for k = 0..4:",
      all(math.isclose(float(hypergeom_prob(k, 52, 4, 5)), aces.pmf(k)) for k in range(5)))

# "at least one" is 1 minus a binomial probability of zero successes
print(f"scipy P(at least one 6 in 4) = {1 - stats.binom.pmf(0, 4, 1/6):.4f}")
```

Expected output:

```text
True
math.perm(10, 3) = 720
scipy P(2 aces) = 0.039930, ours = 0.039930
ours == scipy for k = 0..4: True
scipy P(at least one 6 in 4) = 0.5177
```

Mind the SciPy parameter names: `stats.hypergeom` calls the population size `M`, the number of successes `n` and the number of draws `N`, which is not the convention most textbooks use. For simulation, always create one `np.random.default_rng(seed)` and pass it around instead of using the legacy global `np.random.seed`.

## Common mistakes

- **Adding probabilities of events that overlap.** P(A or B) = P(A) + P(B) only when A and B are disjoint. "At least one 6 in two rolls" is 11/36, not 12/36.
- **Assuming outcomes are equally likely when they are not.** The 11 totals of two dice are not equally likely, and "it either happens or it doesn't" does not make an event 50/50. Count in a space whose outcomes really are symmetric, such as ordered pairs.
- **Reporting a simulation without its error.** An estimate of 0.1664 from a million runs is only trustworthy to about ±0.0004. If two simulated numbers differ by less than a few standard errors, the simulation has not told them apart.
- **Mixing up "some pair matches" and "someone matches me".** Coincidence questions usually ask about any pair, and the number of pairs grows like k²/2.
- **The gambler's fallacy.** After five tails in a row a fair coin is still 50/50 on the next toss. The complement-rule formula 1 − (1 − p)ⁿ is about *future* runs of n tries, not about making up for past ones.

## Summary

- An experiment has a sample space Ω; events are subsets of Ω; P satisfies P(A) ≥ 0, P(Ω) = 1 and additivity for disjoint events.
- Derived rules: P(Aᶜ) = 1 − P(A); P(A ∪ B) = P(A) + P(B) − P(A ∩ B); P(∪ Ai) ≤ Σ P(Ai).
- With equally likely outcomes, P(A) = |A|/|Ω|; count with the product rule, n!/(n−k)! (ordered) and C(n, k) (unordered).
- Monte Carlo estimates a probability by simulation; its standard error is sqrt(p(1−p)/n), so 100× more runs buys one more decimal.
- "At least one" problems are easiest through the complement; 23 people give a 50.7% chance of a shared birthday because they form 253 pairs.

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Kolmogorov, A. N. (1933). *Grundbegriffe der Wahrscheinlichkeitsrechnung*. Springer, Berlin. English translation: *Foundations of the Theory of Probability* (1950), Chelsea, New York.
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 6.1, "Construction of a Probability Space". https://mml-book.com
- Blitzstein, J. K., Hwang, J. (2019). *Introduction to Probability*, 2nd ed. CRC Press. Chapter 1 (counting, birthday problem, de Méré).
- Feller, W. (1968). *An Introduction to Probability Theory and Its Applications*, Vol. 1, 3rd ed. Wiley. Chapter II (combinatorics, the birthday problem).
- SciPy documentation: `scipy.stats.hypergeom`. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hypergeom.html
