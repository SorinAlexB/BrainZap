# 3.2 Conditional probability and Bayes' rule

> Track: **Core** · Time: ~75 min · Prerequisites: [3.1 Probability basics](../01-probability-basics/README.md)
>
> You will be able to: compute conditional probabilities, apply the product rule, the law of total probability and Bayes' rule, test events for independence, and get the medical-test and Monty Hall problems right with exact answers and simulations.

**Origin.** Thomas Bayes's "An Essay towards solving a Problem in the Doctrine of Chances" was published in 1763, two years after his death, when Richard Price sent it to the Royal Society ([Bayes 1763](#references)). Pierre-Simon Laplace stated the rule independently in 1774, for equally likely causes, and gave the general form in his *Théorie analytique des probabilités* (1812).

## Why this matters

A fraud model flags a transaction. The model catches 90% of fraud and wrongly flags only 9% of honest transactions. Is this transaction probably fraud? Most people say yes. If 1 transaction in 100 is fraud, the answer is no: about 91% of the flags are false alarms. The model's *precision* depends on the base rate, not only on the model. The same reasoning decides whether to trust a positive medical test, how a spam filter combines word counts (naive Bayes, chapter [6.9](../../06-classical-ml/09-naive-bayes/README.md)), and how Bayesian inference updates a belief after seeing data (chapter [3.13](../13-bayesian-inference/README.md)).

## Intuition

Imagine 10,000 people, 1% of whom have a disease. A test catches 90% of sick people and wrongly flags 9% of healthy people. Count instead of computing:

| | test positive | test negative | total |
| --- | --- | --- | --- |
| sick | 90 | 10 | 100 |
| healthy | 891 | 9,009 | 9,900 |
| total | 981 | 9,019 | 10,000 |

Of the 981 people who test positive, only 90 are sick: 90/981 ≈ 9.2%. The test is informative (9.2% is nine times the 1% base rate), but most positives are false because healthy people vastly outnumber sick ones. Counting whole people like this, *natural frequencies*, is the most reliable way to avoid the error ([Gigerenzer and Hoffrage 1995](#references)).

Conditioning means *shrinking the sample space*. "Given a positive test" throws away the 9,019 negative rows and asks what fraction of the remaining 981 are sick.

## The idea, precisely

**Conditional probability.** For events A and B with P(B) > 0,

```text
P(A | B) = P(A ∩ B) / P(B)
```

read "the probability of A given B". With equally likely outcomes it is |A ∩ B| / |B|: count inside B only. P(A | B) and P(B | A) are different numbers. P(positive | sick) = 0.90 is the test's sensitivity; P(sick | positive) ≈ 0.09 is what the patient wants to know. Swapping them is the *confusion of the inverse* (in court, the *prosecutor's fallacy*); it usually comes from ignoring the base rate.

**Product rule.** Multiply the definition out: P(A ∩ B) = P(A | B) P(B) = P(B | A) P(A). Applied repeatedly it is the *chain rule*:

```text
P(A1 ∩ A2 ∩ ... ∩ An) = P(A1) · P(A2 | A1) · P(A3 | A1, A2) ··· P(An | A1, ..., An−1)
```

The birthday product in [3.1](../01-probability-basics/README.md) is exactly this: P(person 2 differs from 1) · P(person 3 differs from 1 and 2 | first two differ) · ...

**Law of total probability.** If H1, ..., Hn partition Ω (they are disjoint and one of them must happen), then E is the disjoint union of the pieces E ∩ Hi, and by additivity and the product rule

```text
P(E) = Σi P(E | Hi) P(Hi)
```

For the test: P(+) = P(+ | sick) P(sick) + P(+ | healthy) P(healthy) = 0.9 · 0.01 + 0.09 · 0.99 = 0.0981.

**Bayes' rule.** Divide the two forms of the product rule by P(E) and expand P(E) with the law of total probability:

```text
                P(E | Hi) P(Hi)
P(Hi | E) = ---------------------
             Σj P(E | Hj) P(Hj)
```

The names: P(Hi) is the *prior*, P(E | Hi) the *likelihood*, P(Hi | E) the *posterior*, and the denominator P(E) the *evidence*. For the test, P(sick | +) = 0.009 / 0.0981 ≈ 0.0917.

**Odds form.** The odds of an event are P/(1 − P). Divide Bayes' rule for "sick" by Bayes' rule for "healthy" and P(E) cancels:

```text
posterior odds = prior odds × likelihood ratio,    LR = P(E | sick) / P(E | healthy)
```

For a positive result LR+ = 0.90/0.09 = 10. Prior odds 1:99 become posterior odds 10:99, a probability of 10/109 ≈ 0.0917. A second positive result, *if it is conditionally independent of the first given the true status*, multiplies by 10 again: 100:99, a probability of about 0.50. This is how evidence accumulates.

**Independence.** A and B are *independent* if P(A ∩ B) = P(A) P(B), equivalently P(A | B) = P(A) when P(B) > 0: learning B tells you nothing about A. Independence is a property of the probabilities, not of physical separation, and it can be checked by counting. A and B are *conditionally independent given C* if P(A ∩ B | C) = P(A | C) P(B | C). Neither kind of independence implies the other. Two tests on the same patient are dependent (both are more likely positive if the patient is sick) yet may be conditionally independent given the disease status. Section 6.3 of [Deisenroth et al. (2020)](#references) presents the sum rule, product rule and Bayes' theorem in the same order for general random variables.

## Build it

The functions live in [`src/bayes_rule.py`](src/bayes_rule.py).

### Step 1: conditional probability by counting

Roll two dice. Given that the total is 8, what is the chance the first die is a 6?

```python
import itertools
from fractions import Fraction


def conditional_prob(space, a, b):
    """P(A | B) = |A and B| / |B| on equally likely outcomes."""
    n_b = sum(1 for w in space if b(w))
    if n_b == 0:
        raise ValueError("P(B) = 0")
    return Fraction(sum(1 for w in space if a(w) and b(w)), n_b)


two = list(itertools.product(range(1, 7), repeat=2))
first_is_6 = lambda w: w[0] == 6
total_is_8 = lambda w: sum(w) == 8
total_is_7 = lambda w: sum(w) == 7
print("P(first=6)            =", Fraction(sum(map(first_is_6, two)), 36))
print("P(first=6 | total=8)  =", conditional_prob(two, first_is_6, total_is_8))
print("P(total=8 | first=6)  =", conditional_prob(two, total_is_8, first_is_6))
print("P(first=6 | total=7)  =", conditional_prob(two, first_is_6, total_is_7))
```

Expected output:

```text
P(first=6)            = 1/6
P(first=6 | total=8)  = 1/5
P(total=8 | first=6)  = 1/6
P(first=6 | total=7)  = 1/6
```

Totals of 8 come from (2,6), (3,5), (4,4), (5,3), (6,2), and one of the five has a first die of 6. The two directions differ (1/5 against 1/6). The last line is a surprise worth remembering: "first die is 6" and "total is 7" are independent, because every first die value leaves exactly one way to reach 7.

### Step 2: Bayes' rule for any partition

```python
def bayes(priors, likelihoods):
    """Posterior for each hypothesis: likelihood * prior / evidence."""
    evidence = sum(p * l for p, l in zip(priors, likelihoods))
    return [p * l / evidence for p, l in zip(priors, likelihoods)]


prevalence, sensitivity, specificity = 0.01, 0.90, 0.91
post = bayes([prevalence, 1 - prevalence], [sensitivity, 1 - specificity])
print(f"P(sick | +) = {post[0]:.4f}")
print(f"P(+)        = {sensitivity * prevalence + (1 - specificity) * (1 - prevalence):.4f}")

# Exact version with fractions: the table's 90 / 981.
exact = bayes([Fraction(1, 100), Fraction(99, 100)], [Fraction(9, 10), Fraction(9, 100)])
print("exact       =", exact[0])
```

Expected output:

```text
P(sick | +) = 0.0917
P(+)        = 0.0981
exact       = 10/109
```

10/109 is the same number as 90/981 from the table: both equal the odds-form answer.

### Step 3: the base rate decides

Hold the test fixed and change who takes it. A rare disease in a screening programme and a common one in a clinic give very different answers from the same test.

```python
for prev in [0.001, 0.01, 0.1, 0.5]:
    ppv = bayes([prev, 1 - prev], [sensitivity, 1 - specificity])[0]
    print(f"prevalence {prev:>5.1%}:  P(sick | +) = {ppv:.3f}")
```

Expected output:

```text
prevalence  0.1%:  P(sick | +) = 0.010
prevalence  1.0%:  P(sick | +) = 0.092
prevalence 10.0%:  P(sick | +) = 0.526
prevalence 50.0%:  P(sick | +) = 0.909
```

A classic study put a version of this question to staff and students at Harvard Medical School: prevalence 1 in 1,000, false-positive rate 5%. The most common answer was 95%; the correct answer, assuming the test catches every case, is about 2% ([Casscells et al. 1978](#references)).

### Step 4: check by simulation

Simulate a million people, then look only at those who tested positive.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 1_000_000
sick = rng.random(n) < prevalence
u = rng.random(n)
positive = np.where(sick, u < sensitivity, u < 1 - specificity)

ppv_sim = sick[positive].mean()
se = np.sqrt(ppv_sim * (1 - ppv_sim) / positive.sum())
print(f"positives: {positive.sum():,}")
print(f"simulated P(sick | +) = {ppv_sim:.4f} +/- {se:.4f}   exact = {post[0]:.4f}")
```

Expected output:

```text
positives: 97,850
simulated P(sick | +) = 0.0916 +/- 0.0009   exact = 0.0917
```

`sick[positive]` is conditioning in code: keep only the rows where B happened, then take the frequency of A among them.

### Step 5: repeated tests and the odds form

```python
def odds(p):
    return p / (1 - p)


lr_pos = sensitivity / (1 - specificity)
p = prevalence
for k in range(1, 4):
    p = bayes([p, 1 - p], [sensitivity, 1 - specificity])[0]
    print(f"positives so far: {k}  P(sick) = {p:.4f}, odds = {odds(p):.4f}")
print(f"LR+ = {lr_pos:.1f}, prior odds = {odds(prevalence):.5f}")
```

Expected output:

```text
positives so far: 1  P(sick) = 0.0917, odds = 0.1010
positives so far: 2  P(sick) = 0.5025, odds = 1.0101
positives so far: 3  P(sick) = 0.9099, odds = 10.1010
LR+ = 10.0, prior odds = 0.01010
```

Each positive multiplies the odds by exactly LR+ = 10, and yesterday's posterior is today's prior. The calculation is only valid if the tests are conditionally independent given disease status. Repeating the same assay on the same sample usually repeats the same error, so in practice a confirmatory test is a *different* test.

### Step 6: Monty Hall

A game show has three doors: a car behind one, goats behind two. You pick a door. The host, who knows where the car is, opens one of the other doors to reveal a goat and offers a switch to the remaining closed door. Should you switch? The puzzle was posed in this form by Steve Selvin in 1975 and caused a public storm when Marilyn vos Savant answered it in *Parade* magazine in 1990.

Enumerate the joint space (car location, your pick, the door the host leaves closed) with its probabilities. If your pick is wrong (probability 2/3), the host has no choice: he must leave the car closed, so switching wins. If your pick is right (1/3), switching loses.

```python
def monty_hall_exact(switch, n_doors=3):
    win = Fraction(0)
    doors = range(n_doors)
    for car, pick in itertools.product(doors, doors):
        p_cp = Fraction(1, n_doors * n_doors)
        left = [car] if car != pick else [d for d in doors if d != pick]
        for other in left:                       # host picks uniformly among allowed doors
            final = other if switch else pick
            win += p_cp / len(left) * (final == car)
    return win


def monty_hall_play(switch, n_trials, seed=0):
    """Play the 3-door game literally, door by door."""
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(n_trials):
        car, pick = int(rng.integers(3)), int(rng.integers(3))
        goats = [d for d in range(3) if d != pick and d != car]
        opened = goats[int(rng.integers(len(goats)))]
        if switch:
            pick = next(d for d in range(3) if d != pick and d != opened)
        wins += pick == car
    return wins / n_trials


for switch in [False, True]:
    print(f"switch={switch!s:5}  exact={monty_hall_exact(switch)}  "
          f"simulated={monty_hall_play(switch, 30_000, seed=1):.4f}")
print("100 doors, host leaves one other closed, switch:", monty_hall_exact(True, 100))
```

Expected output:

```text
switch=False  exact=1/3  simulated=0.3326
switch=True   exact=2/3  simulated=0.6674
100 doors, host leaves one other closed, switch: 99/100
```

Bayes' rule says the same thing. Say you pick door 1 and the host opens door 3. Let Ci be "car behind door i", each with prior 1/3. The likelihood of "host opens 3" is 1/2 under C1 (he could open 2 or 3), 1 under C2 (he must open 3), and 0 under C3. The posterior is proportional to (1/3 · 1/2, 1/3 · 1, 0), which normalises to (1/3, 2/3, 0). The host's *knowledge* is what makes his action informative. If he opened a door at random and it happened to show a goat, the answer would be 1/2; exercise 4 asks you to show it.

## Use it

Precision and recall in scikit-learn are the same conditional probabilities. Precision is P(sick | predicted positive), recall is P(predicted positive | sick). Feed the simulated people into `sklearn.metrics` and compare with the formulas from [`src/bayes_rule.py`](src/bayes_rule.py).

```python
from scipy import stats
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from bayes_rule import posterior_after_tests, positive_predictive_value

print(f"precision (sklearn) = {precision_score(sick, positive):.4f}   "
      f"PPV formula = {positive_predictive_value(prevalence, sensitivity, specificity):.4f}")
print(f"recall    (sklearn) = {recall_score(sick, positive):.4f}   sensitivity = {sensitivity}")
tn, fp, fn, tp = confusion_matrix(sick, positive).ravel()
print(f"specificity from confusion matrix = {tn / (tn + fp):.4f}")

# Two positives out of two tests, via the binomial likelihood of the counts
like_sick = stats.binom.pmf(2, 2, sensitivity)
like_healthy = stats.binom.pmf(2, 2, 1 - specificity)
via_scipy = bayes([prevalence, 1 - prevalence], [like_sick, like_healthy])[0]
print(f"two positives: sequential = {posterior_after_tests(prevalence, sensitivity, specificity, [True, True]):.4f}, "
      f"binomial likelihood = {via_scipy:.4f}")
```

Expected output:

```text
precision (sklearn) = 0.0916   PPV formula = 0.0917
recall    (sklearn) = 0.8969   sensitivity = 0.9
specificity from confusion matrix = 0.9102
two positives: sequential = 0.5025, binomial likelihood = 0.5025
```

Updating one test at a time and updating once with the joint likelihood of both results give the same posterior. That consistency holds for Bayes' rule in general, because P(H | E1, E2) ∝ P(E2 | H, E1) P(H | E1). Conditional independence of the tests is what lets each step use the single-test likelihood P(E2 | H) alone.

## Common mistakes

- **Confusing P(A | B) with P(B | A).** Sensitivity P(+ | sick) is a property of the test; P(sick | +) also depends on the base rate. A model with 99% recall can still have terrible precision on rare classes.
- **Ignoring the base rate.** The same test gives 1% or 91% depending on who takes it. When you deploy a classifier to a population with a different class balance from your test set, its precision changes even though its recall does not.
- **Assuming repeated evidence is independent.** Multiplying likelihood ratios is only valid under conditional independence. Five reviews from the same source, or five runs of the same assay, are not five independent pieces of evidence.
- **Treating disjoint events as independent.** If A and B are disjoint with positive probabilities, then P(A ∩ B) = 0 ≠ P(A) P(B): knowing A happened tells you B did not, so they are strongly dependent.
- **Forgetting how the evidence was produced.** In Monty Hall the host's rule (he knows and always shows a goat) is part of the model. The same observed door with a different rule gives a different posterior.

## Summary

- P(A | B) = P(A ∩ B) / P(B): restrict to B, then measure A inside it.
- Product rule P(A ∩ B) = P(A | B) P(B); law of total probability P(E) = Σ P(E | Hi) P(Hi).
- Bayes: posterior = likelihood × prior / evidence; in odds form, posterior odds = prior odds × likelihood ratio.
- A 90%-sensitive, 91%-specific test for a 1%-prevalence disease gives P(sick | +) = 10/109 ≈ 9%: base rates dominate.
- Independence means P(A ∩ B) = P(A) P(B); conditional independence is a different property. In Monty Hall switching wins with probability 2/3 because the host's choice carries information.

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Bayes, T. (1763). An essay towards solving a problem in the doctrine of chances. *Philosophical Transactions of the Royal Society of London*, 53, 370–418. https://doi.org/10.1098/rstl.1763.0053
- Laplace, P.-S. (1812). *Théorie analytique des probabilités*. Paris: Courcier.
- Laplace, P.-S. (1774). Mémoire sur la probabilité des causes par les événements. *Mémoires de l'Académie royale des sciences de Paris*, 6, 621–656.
- Casscells, W., Schoenberger, A., Graboys, T. B. (1978). Interpretation by physicians of clinical laboratory results. *New England Journal of Medicine*, 299(18), 999–1001. https://doi.org/10.1056/NEJM197811022991808
- Gigerenzer, G., Hoffrage, U. (1995). How to improve Bayesian reasoning without instruction: frequency formats. *Psychological Review*, 102(4), 684–704. https://doi.org/10.1037/0033-295X.102.4.684
- Selvin, S. (1975). A problem in probability (letter to the editor). *The American Statistician*, 29(1), 67.
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 6.3, "Sum Rule, Product Rule, and Bayes' Theorem". https://mml-book.com
- Blitzstein, J. K., Hwang, J. (2019). *Introduction to Probability*, 2nd ed. CRC Press. Chapter 2, "Conditional probability".
