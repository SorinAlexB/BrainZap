# 3.19 Conditional expectation and first-step analysis

> Track: **Deep** · Time: ~75 min · Prerequisites: [3.4 Expectation, variance, covariance](../04-expectation-variance-covariance/README.md), [3.2 Conditional probability and Bayes' rule](../02-conditional-probability-and-bayes/README.md), [2.3 Matrices and linear maps](../../02-math-foundations/03-matrices-and-linear-maps/README.md)
>
> You will be able to: treat E[Y | X] as a random variable and as the best predictor of Y from X under squared error, apply Adam's law (E[E[Y | X]] = E[Y]) and Eve's law (Var Y = E[Var(Y | X)] + Var(E[Y | X])) to random sums, solve gambler's ruin and waiting-time problems by first-step analysis as a linear system, explain why HT takes 4 tosses on average and HH takes 6, and compute expectations with indicator variables (coupon collector, distinct values, the birthday problem).

**Origin.** Conditional expectation in its modern measure-theoretic form is Kolmogorov's (1933). First-step analysis is the standard tool for Markov chains, going back to the gambler's ruin problem studied by Pascal, Fermat and Huygens (1650s). The pattern-waiting results are Penney's ([Penney 1969](#references)) and the martingale treatment of [Li 1980](#references). The names "Adam's law" and "Eve's law" are from Joe Blitzstein and Jessica Hwang's *Introduction to Probability* ([Blitzstein and Hwang 2019](#references), chapter 9), which this chapter follows; every result here is checked by simulation.

## Why this matters

Almost every ML model estimates a conditional expectation. Least-squares regression estimates E[Y | X]; a classifier trained with cross-entropy estimates P(Y = k | X), which is E[1{Y = k} | X]; a value function in RL is an expected return given a state. Knowing that E[Y | X] is the best possible predictor under squared loss says what a perfect model would reach, and Eve's law splits the error into the part any model could remove and the irreducible noise. First-step analysis is how expected hitting times, absorption probabilities and RL value functions are computed exactly: condition on what happens first, then solve the resulting linear equations.

## Intuition

To predict Y knowing X, average Y over all outcomes that share the observed X. That average is itself random, because X is: before X is revealed, E[Y | X] is a random variable, and averaging it again gives back E[Y]. For problems that unfold step by step, condition on the first step: the rest of the problem looks like the original problem from a new starting point, which turns an infinite process into a finite set of equations.

```mermaid
flowchart TD
  q([Quantity to compute:<br/>E Y, a probability, a waiting time]):::client --> cond{"Condition on what?"}
  cond -->|"another variable X"| adam[Adam's law: E Y = E E Y given X<br/>Eve's law: Var Y = E Var + Var E]:::service
  cond -->|"the first step"| fsa[First-step analysis:<br/>one equation per state]:::service
  cond -->|"indicator events"| ind[Linearity: E count =<br/>sum of probabilities]:::service
  adam --> pred[E Y given X is the best<br/>squared-error predictor]:::data
  fsa --> solve[Solve the linear system:<br/>ruin, hitting times, patterns]:::data
  ind --> closed[Closed forms: coupons,<br/>distinct values, birthdays]:::data
  fsa -->|"forget a boundary condition"| wrong[Singular or wrong system]:::risk
  ind -->|"assume independence"| wrong2[Not needed for linearity;<br/>needed for variances]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Three ways of conditioning cover most expectation problems: on another variable, on the first step, or on indicator events.

## The idea, precisely

**Conditional expectation.** For discrete $X$, $E[Y \mid X = x] = \sum_y y\,P(Y = y \mid X = x)$, a function $g(x)$; $E[Y \mid X]$ is the random variable $g(X)$. Among all functions $h$, $g$ minimises $E[(Y - h(X))^2]$, and $Y - g(X)$ is uncorrelated with every function of $X$ (the projection property).

**Adam's law (tower property).** $E[E[Y \mid X]] = E[Y]$.

**Eve's law (total variance).** $\operatorname{Var}(Y) = E[\operatorname{Var}(Y \mid X)] + \operatorname{Var}(E[Y \mid X])$: unexplained plus explained variance. $R^2$ of the best predictor is the explained share.

**Random sums.** If $S = \sum_{i=1}^N X_i$ with $N$ independent of i.i.d. $X_i$: $E[S] = E[N]E[X]$ (Wald) and $\operatorname{Var}(S) = E[N]\operatorname{Var}(X) + \operatorname{Var}(N)E[X]^2$.

**First-step analysis.** For a process on states with a target set, let $h_i$ be the quantity of interest from state $i$. Conditioning on the first transition gives $h_i = c_i + \sum_j P_{ij} h_j$ with boundary values on the target set, a linear system. Gambler's ruin with win probability $p$, $q = 1 - p$, $r = q/p$: $P(\text{reach } N \text{ from } i) = \frac{1 - r^i}{1 - r^N}$ ($i/N$ if $p = \tfrac12$).

**Indicators.** If $C = \sum_k I_k$, then $E[C] = \sum_k P(I_k = 1)$, with no independence needed. Coupon collector with $n$ types: $E[T] = n\sum_{k=1}^n \frac1k \approx n \ln n$.

## Build it

The code is in [`src/conditional_expectation.py`](src/conditional_expectation.py).

### Step 1: E[Y | X] is the best predictor

Roll two dice; X is the first die, Y the sum. Estimate E[Y | X] from data and compare its squared error with predicting the overall mean.

```python
import numpy as np
from conditional_expectation import *

x, y = two_dice(100_000)
g = conditional_mean_by_group(x, y)
print("E[Y | X = x] estimated:", {int(k): round(v, 2) for k, v in g.items()}, " (exact: x + 3.5)")
pred = np.vectorize(g.get)(x)
print(f"squared error of E[Y | X]: {mse(pred, y):.3f}   of E[Y]: {mse(np.full(len(y), y.mean()), y):.3f}")
print(f"Adam's law: mean of E[Y | X] = {pred.mean():.3f}, mean of Y = {y.mean():.3f}")
within = np.mean([y[x == v].var() for v in range(1, 7)])
between = pred.var()
print(f"Eve's law: E[Var(Y|X)] {within:.3f} + Var(E[Y|X]) {between:.3f} = {within + between:.3f}; Var(Y) = {y.var():.3f}")
```

Expected output:

```text
E[Y | X = x] estimated: {1: 4.5, 2: 5.53, 3: 6.49, 4: 7.51, 5: 8.49, 6: 9.49}  (exact: x + 3.5)
squared error of E[Y | X]: 2.927   of E[Y]: 5.821
Adam's law: mean of E[Y | X] = 6.999, mean of Y = 6.999
Eve's law: E[Var(Y|X)] 2.927 + Var(E[Y|X]) 2.895 = 5.821; Var(Y) = 5.821
```

Knowing the first die halves the squared error, and no function of X can do better than the conditional mean: the remaining 2.92 (the variance of the second die, 35/12) is noise with respect to X. Eve's law splits the total variance 5.83 into exactly these two parts. A regression model on X is judged against this floor: its error minus 2.92 is what it could still learn.

### Step 2: random sums

An insurer receives a Poisson(4) number of claims a day, each Normal with mean 10 and standard deviation 3. What are the mean and variance of the daily total?

```python
s = random_sum(200_000, lam=4, mean_x=10, sd_x=3)
mean, var = random_sum_moments(4, 10, 3)
print(f"simulated: mean {s.mean():.2f}, variance {s.var():.1f}")
print(f"Adam and Eve: mean {mean:.2f}, variance {var:.1f}  (= 4*9 for claim noise + 4*100 for the claim count)")
```

Expected output:

```text
simulated: mean 40.03, variance 437.0
Adam and Eve: mean 40.00, variance 436.0  (= 4*9 for claim noise + 4*100 for the claim count)
```

Most of the variance (400 of 436) comes from not knowing *how many* claims arrive, not from the size of each. Eve's law makes that split explicit, which is how risk is attributed and how hierarchical models (number of events times size per event) are reasoned about.

### Step 3: gambler's ruin by first-step analysis

A gambler with 5 wants to reach 10, betting 1 at a time with a 45% chance of winning each bet. Write one equation per bankroll, solve the system, and check by simulation.

```python
w, d = first_step_solve(10, 0.45)
sim_w, sim_d = simulate_ruin(5, 10, 0.45, n_sims=5000)
print(f"P(reach 10 from 5): linear system {w[5]:.4f}, formula {ruin_probability(5, 10, 0.45):.4f}, simulation {sim_w:.4f}")
print(f"expected number of bets: linear system {d[5]:.2f}, simulation {sim_d:.2f}")
print("win probability by starting bankroll:", " ".join(f"{v:.2f}" for v in w))
print(f"fair game from 5: {ruin_probability(5, 10, 0.5):.2f}; reach 100 from 50 at p = 0.45: {ruin_probability(50, 100, 0.45):.6f}")
```

Expected output:

```text
P(reach 10 from 5): linear system 0.2683, formula 0.2683, simulation 0.2742
expected number of bets: linear system 23.17, simulation 22.92
win probability by starting bankroll: 0.00 0.03 0.08 0.13 0.19 0.27 0.36 0.48 0.62 0.79 1.00
fair game from 5: 0.50; reach 100 from 50 at p = 0.45: 0.000044
```

A small edge against the player compounds: 45% per bet gives 27% of doubling a bankroll of 5, and essentially zero of doubling 50. Each equation says "my chance from here is the average of my chances one step later"; the boundary values (0 at ruin, 1 at the target) pin the solution down. RL's Bellman equation for a fixed policy ([11.2](../../11-reinforcement-learning/02-markov-decision-processes/README.md)) is the same system with rewards.

### Step 4: why HH takes longer than HT

Toss a fair coin until a pattern appears. The states are "how much of the pattern is matched so far"; first-step analysis gives the expected wait.

```python
for pattern in ["HT", "HH", "THH", "HTH", "HHH"]:
    print(f"{pattern:4}: first-step analysis {expected_wait_pattern(pattern):5.1f}, simulation {simulate_wait(pattern, 5000):6.2f}")
```

Expected output:

```text
HT  : first-step analysis   4.0, simulation   3.95
HH  : first-step analysis   6.0, simulation   6.03
THH : first-step analysis   8.0, simulation   8.04
HTH : first-step analysis  10.0, simulation   9.95
HHH : first-step analysis  14.0, simulation  14.01
```

Both two-toss patterns have probability 1/4 at any position, yet HT takes 4 tosses on average and HH takes 6. After a failed HH (H then T), all progress is lost; after a failed HT (H then H), the second H is already a fresh start. Patterns that overlap themselves (HH, HTH, HHH) take longer, which matters for run detection in monitoring and for string search.

### Step 5: indicators and linearity

Expected number of distinct birthdays among 23 people, expected draws to collect 50 coupons, and the birthday problem itself.

```python
print(f"distinct birthdays among 23: formula {expected_distinct(365, 23):.3f}, simulation {simulate_distinct(365, 23):.3f}")
print(f"draws to collect all 50 coupons: {coupon_collector_mean(50):.1f} (50 ln 50 = {50 * np.log(50):.1f})")
p_shared = 1 - np.prod([(365 - k) / 365 for k in range(23)])
print(f"P(some shared birthday among 23) = {p_shared:.3f}; expected number of shared pairs = {23 * 22 / 2 / 365:.3f}")
```

Expected output:

```text
distinct birthdays among 23: formula 22.320, simulation 22.339
draws to collect all 50 coupons: 225.0 (50 ln 50 = 195.6)
P(some shared birthday among 23) = 0.507; expected number of shared pairs = 0.693
```

Each expectation is a sum of simple probabilities. For distinct values, one indicator per possible value ("was it drawn at least once?"); for shared pairs, one per pair of people, 253 pairs times 1/365. The indicators are dependent, and it does not matter: expectation is linear regardless. Coupon collecting needs about $n \ln n$ draws, which is why covering all classes or all users by random sampling takes far longer than the number of classes.

## Use it

scikit-learn's estimators are conditional-expectation machines: a decision tree predicts the mean of Y in each leaf, exactly the group-average estimator of step 1 with groups learned from data.

```python
from sklearn.tree import DecisionTreeRegressor
tree = DecisionTreeRegressor(max_depth=3).fit(x.reshape(-1, 1), y)
print("tree predictions for x = 1..6:", np.round(tree.predict(np.arange(1, 7).reshape(-1, 1)), 3))
print(f"tree R^2 {tree.score(x.reshape(-1, 1), y):.3f}; explained share from Eve's law {between / y.var():.3f}")
```

Expected output:

```text
tree predictions for x = 1..6: [4.496 5.53  6.488 7.507 8.494 9.495]
tree R^2 0.497; explained share from Eve's law 0.497
```

The tree recovers E[Y | X] and its R² equals the explained-variance share from Eve's law: the best any model of X can do here.

## Common mistakes

- **Treating E[Y | X] as a number.** It is a function of X, hence a random variable; E[Y | X = x] is the number.
- **Dropping the second term of Eve's law.** Var(Y) is not just the average conditional variance; the variance of the conditional mean (explained variance) must be added.
- **Forgetting boundary conditions in first-step analysis.** Without them the system is singular or describes a different problem.
- **Assuming equally likely patterns take equally long.** Self-overlap changes waiting times.
- **Thinking linearity of expectation needs independence.** It never does; variances of sums do need covariances.

## Summary

- E[Y | X] is a random variable and the best squared-error predictor of Y from X.
- Adam's law: E[E[Y | X]] = E[Y]. Eve's law: total variance = average conditional variance + variance of the conditional mean.
- Random sums: E[S] = E[N]E[X]; Var(S) = E[N]Var(X) + Var(N)E[X]².
- First-step analysis turns hitting probabilities and expected times into linear systems (gambler's ruin, pattern waits).
- Indicators make expectations of counts sums of probabilities, without independence.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kolmogorov, A. N. (1933). *Grundbegriffe der Wahrscheinlichkeitsrechnung*. Springer.
- Penney, W. (1969). Problem 95: Penney-ante. *Journal of Recreational Mathematics*, 2, 241.
- Li, S.-Y. R. (1980). A martingale approach to the study of occurrence of sequence patterns in repeated experiments. *Annals of Probability*, 8(6), 1171-1176.
- Blitzstein, J. K., Hwang, J. (2019). *Introduction to Probability*, 2nd ed. CRC Press. Chapters 4 (indicators), 9 (conditional expectation) and 11 (first-step analysis). https://projects.iq.harvard.edu/stat110
- Grinstead, C. M., Snell, J. L. (1997). *Introduction to Probability*. American Mathematical Society. Chapter 11 (absorbing Markov chains).
