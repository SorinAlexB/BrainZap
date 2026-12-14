# 11.1 Multi-armed bandits

> Track: **Core** · Time: ~75 min · Prerequisites: [3.4 Expectation, variance, covariance](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md), [3.13 Bayesian inference](../../03-probability-and-statistics/13-bayesian-inference/README.md), [5.6 Experiment design and A/B testing](../../05-data-science/06-experiments-and-ab-testing/README.md)
>
> You will be able to: implement epsilon-greedy, UCB1 and Thompson sampling, measure their regret, and explain why constant exploration costs regret that grows linearly in time while UCB1 and Thompson sampling pay only logarithmically.

**Origin.** William R. Thompson proposed sampling from the posterior to decide which of two treatments to give next ([Thompson 1933](#references)). Herbert Robbins framed the sequential design problem in 1952, and Lai and Robbins proved in 1985 that regret must grow at least logarithmically in time ([Lai and Robbins 1985](#references)). The UCB1 algorithm with a finite-time regret guarantee is due to Auer, Cesa-Bianchi and Fischer ([Auer et al. 2002](#references)).

## Why this matters

You run a website with five headline variants and want as many clicks as possible. A classic A/B test shows each variant to a fixed share of visitors until the test ends: you learn which is best, but every visitor sent to a worse variant costs clicks in expectation. A bandit algorithm learns and earns at the same time, shifting traffic toward the winners as evidence comes in. The same trade-off, called **exploration versus exploitation**, sits at the heart of all of reinforcement learning: an agent must sometimes try actions that look worse to find out whether they are actually better. Bandits are the simplest setting where you can see this trade-off clearly and measure it exactly.

## Intuition

A **k-armed bandit** is a row of k slot machines ("one-armed bandits"). Each arm a pays a random reward with an unknown mean μ(a). At each step t = 1, 2, ..., T you pull one arm and see only its reward. Your goal is the largest total reward.

Take five arms that pay 1 with probabilities 0.3, 0.5, 0.55, 0.6 and 0.7, and 0 otherwise. Three strategies:

- **Always pull the arm that looks best so far (greedy).** If the first pull of the 0.5 arm happens to pay 1, it looks perfect and greedy may never try anything else. It gets stuck.
- **Usually pull the best-looking arm, but with probability ε pull a random one (epsilon-greedy).** It never gets stuck, but it keeps wasting a fraction ε of its pulls forever, even when it already knows the answer.
- **Be optimistic about arms you know little about (UCB) or act on a random guess drawn from your beliefs (Thompson sampling).** Arms tried few times get the benefit of the doubt; once an arm has been tried often enough to be clearly worse, it is almost never pulled again.

Cost is measured by **regret**: how much reward you lost compared with someone who knew the best arm from the start and pulled it every time.

## The idea, precisely

### Values and the incremental mean

The **value** of arm a is its expected reward q*(a) = E[R | A = a], written μ(a) for short. The best mean is μ* = max_a μ(a), and the **gap** of arm a is Δ(a) = μ* − μ(a) ≥ 0.

An agent estimates μ(a) by the sample mean Q_n of the first n rewards from that arm. Storing all rewards is unnecessary, because

```text
Q_n = (1/n) Σ_{i=1..n} R_i
    = (1/n) (R_n + (n−1) Q_{n−1})
    = Q_{n−1} + (1/n) (R_n − Q_{n−1})
```

The last line reads "new estimate = old estimate + step size × (target − old estimate)". Almost every algorithm in this part updates its estimates in this shape.

### Regret

Let A_t be the arm pulled at step t and N_a(T) the number of times arm a was pulled in T steps. The (pseudo-)regret after T steps is

```text
R_T = T μ* − E[ Σ_{t=1..T} μ(A_t) ] = Σ_a Δ(a) · E[N_a(T)]
```

The second form follows by grouping the steps by which arm was pulled: each pull of arm a costs exactly Δ(a) in expectation. So **regret is the expected number of pulls of each bad arm, weighted by how bad it is.** A good algorithm keeps E[N_a(T)] small for every arm with Δ(a) > 0.

- **Greedy** can lock onto a bad arm forever, so N_a(T) grows like T for that arm: linear regret.
- **Epsilon-greedy with constant ε** pulls every arm with probability at least ε/k at every step, so E[N_a(T)] ≥ εT/k and R_T ≥ (ε/k) T Σ_a Δ(a): linear regret, with a small slope.
- Lai and Robbins showed that no algorithm that is good on every problem can do better than logarithmic: for large T, R_T is at least about C · ln T, where C = Σ_{a: Δ(a)>0} Δ(a) / KL(μ(a) ‖ μ*) and KL is the Kullback-Leibler divergence between the two reward distributions.

### UCB1: optimism in the face of uncertainty

Hoeffding's inequality says that for n independent rewards in [0, 1] with mean μ and sample mean Q_n,

```text
P( μ > Q_n + u ) ≤ exp(−2 n u²)
```

Choose u so this probability is tiny and shrinks with time, say t⁻⁴. Solving exp(−2 n u²) = t⁻⁴ gives u = sqrt(2 ln t / n). UCB1 pulls each arm once, then always pulls

```text
A_t = argmax_a [ Q(a) + sqrt( 2 ln t / N_a ) ]
```

where t is the number of pulls so far. The bonus is large for arms tried few times and shrinks as N_a grows; the slow growth of ln t means every arm is retried occasionally, but less and less often. Auer et al. proved that for every T,

```text
E[R_T] ≤ 8 Σ_{a: Δ(a)>0} (ln T) / Δ(a)  +  (1 + π²/3) Σ_a Δ(a)
```

Logarithmic regret, with no tuning parameter. The constant 8 is loose; in practice UCB1 explores more than it needs to.

### Thompson sampling: probability matching

Put a prior on each arm's success probability. For 0/1 rewards the convenient choice is a Beta(α, β) distribution, whose mean is α / (α + β). Beta is conjugate to the Bernoulli likelihood: after observing reward r ∈ {0, 1},

```text
Beta(α, β)  →  Beta(α + r, β + 1 − r)
```

so the posterior simply counts successes and failures (Beta(1, 1) is the uniform prior). At each step Thompson sampling draws one sample θ(a) from each arm's posterior and pulls the arm with the largest sample. As a result it pulls each arm with exactly the posterior probability that this arm is the best one: an arm that is probably bad is rarely pulled, and an arm whose posterior is still wide gets a fair number of chances. Agrawal and Goyal proved that it achieves logarithmic regret ([Agrawal and Goyal 2012](#references)), and in the experiments of Chapelle and Li ([2011](#references)) it matched or beat UCB-style methods.

## Build it

The code lives in [`src/bandits.py`](src/bandits.py). The pieces are shown here so you can run them step by step.

### Step 1: the environment

```python
import math
import numpy as np


class BernoulliBandit:
    """k arms; pulling arm a pays 1 with probability probs[a], else 0."""

    def __init__(self, probs, seed=0):
        self.probs = np.asarray(probs, dtype=float)
        self.k = len(self.probs)
        self.rng = np.random.default_rng(seed)

    def pull(self, arm):
        return float(self.rng.random() < self.probs[arm])


PROBS = [0.3, 0.5, 0.55, 0.6, 0.7]
bandit = BernoulliBandit(PROBS, seed=0)
pulls = [bandit.pull(4) for _ in range(10_000)]
print(f"empirical mean of arm 4: {np.mean(pulls):.3f} (true 0.7)")
```

```text
empirical mean of arm 4: 0.700 (true 0.7)
```

### Step 2: three agents with the same interface

Each agent has `select()` to choose an arm and `update(arm, reward)` to learn. Ties are broken at random, which matters for greedy agents whose estimates all start at 0.

```python
class EpsilonGreedy:
    def __init__(self, k, eps, seed=0):
        self.k, self.eps = k, eps
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(k, dtype=int)
        self.values = np.zeros(k)

    def select(self):
        if self.rng.random() < self.eps:
            return int(self.rng.integers(self.k))
        best = np.flatnonzero(self.values == self.values.max())
        return int(self.rng.choice(best))

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


class UCB1:
    def __init__(self, k, c=math.sqrt(2)):
        self.k, self.c = k, c
        self.counts = np.zeros(k, dtype=int)
        self.values = np.zeros(k)
        self.t = 0

    def select(self):
        untried = np.flatnonzero(self.counts == 0)
        if len(untried):
            return int(untried[0])
        bonus = self.c * np.sqrt(math.log(self.t) / self.counts)
        return int(np.argmax(self.values + bonus))

    def update(self, arm, reward):
        self.t += 1
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


class ThompsonBernoulli:
    def __init__(self, k, seed=0):
        self.rng = np.random.default_rng(seed)
        self.alpha = np.ones(k)        # 1 + successes
        self.beta = np.ones(k)         # 1 + failures

    def select(self):
        return int(np.argmax(self.rng.beta(self.alpha, self.beta)))

    def update(self, arm, reward):
        self.alpha[arm] += reward
        self.beta[arm] += 1.0 - reward
```

UCB1 uses c = sqrt(2), which turns `c * sqrt(ln t / n)` into the `sqrt(2 ln t / n)` derived above.

### Step 3: play and measure regret

Regret uses the true means, which only we (not the agent) know. Because it uses the mean of the arm pulled rather than the random reward received, this pseudo-regret is far less noisy than counting lost clicks.

```python
def run(bandit, agent, steps):
    arms = np.empty(steps, dtype=int)
    for t in range(steps):
        a = agent.select()
        agent.update(a, bandit.pull(a))
        arms[t] = a
    return arms


def cumulative_regret(probs, arms):
    probs = np.asarray(probs)
    return np.cumsum(probs.max() - probs[arms])


arms = run(BernoulliBandit(PROBS, seed=1), ThompsonBernoulli(5, seed=2), 2000)
print("pulls per arm:", np.bincount(arms, minlength=5))
print(f"regret after 2000 steps: {cumulative_regret(PROBS, arms)[-1]:.1f}")
```

```text
pulls per arm: [  16   63   29   60 1832]
regret after 2000 steps: 29.3
```

Thompson sampling spent 1,832 of 2,000 pulls on the best arm. Check the regret by hand with the decomposition R_T = Σ_a Δ(a) N_a(T): the gaps are 0.4, 0.2, 0.15, 0.1 and 0, so 0.4·16 + 0.2·63 + 0.15·29 + 0.1·60 = 6.4 + 12.6 + 4.35 + 6.0 ≈ 29.3, the number printed.

### Step 4: compare the strategies

Regret from one run is noisy, so average 50 independent runs (different seeds for the bandit and the agent) of 5,000 steps each. This takes about 10 seconds.

```python
def mean_regret(make_agent, steps=5000, runs=50):
    total = np.zeros(steps)
    for s in range(runs):
        arms = run(BernoulliBandit(PROBS, seed=1000 + s), make_agent(s), steps)
        total += cumulative_regret(PROBS, arms)
    return total / runs


agents = {
    "greedy": lambda s: EpsilonGreedy(5, 0.0, seed=s),
    "eps=0.1": lambda s: EpsilonGreedy(5, 0.1, seed=s),
    "UCB1": lambda s: UCB1(5),
    "Thompson": lambda s: ThompsonBernoulli(5, seed=s),
}
curves = {name: mean_regret(make) for name, make in agents.items()}
checkpoints = [100, 500, 1000, 2000, 5000]
print(f"{'T':>10}" + "".join(f"{t:>8}" for t in checkpoints))
for name, c in curves.items():
    print(f"{name:>10}" + "".join(f"{c[t - 1]:>8.1f}" for t in checkpoints))
```

```text
         T     100     500    1000    2000    5000
    greedy    12.8    64.0   128.0   256.0   640.0
   eps=0.1    10.0    30.2    43.8    65.8   120.3
      UCB1    12.9    48.7    79.6   121.7   190.2
  Thompson     9.7    25.5    31.0    35.4    41.7
```

Read the table row by row:

- **Greedy** grows in a straight line: 0.128 per step. With 0/1 rewards and estimates starting at 0, the first arm that pays out has a positive estimate while all others stay at 0, so greedy locks onto it forever. If each pull pays out with probability p(a), the arm that pays out first is arm a with probability p(a) / Σ p, so the expected cost per step is Σ p(a)Δ(a) / Σ p(a) = 0.3625 / 2.65 ≈ 0.137; our 50 runs give 0.128.
- **Epsilon-greedy** also grows linearly once it has learned, with slope (120.3 − 65.8) / 3000 ≈ 0.018 per step. The theory predicts the cost of forced exploration: a random pull costs the average gap (0.4 + 0.2 + 0.15 + 0.1 + 0) / 5 = 0.17, and it happens with probability 0.1, so about 0.017 per step.
- **UCB1** is worse than epsilon-greedy at this horizon, because its bonus is conservative. But its slope keeps falling: 0.080 regret per step over the first 1,000 steps, 0.042 over the next 1,000, and (190.2 − 121.7) / 3000 ≈ 0.023 over the last 3,000. Epsilon-greedy's slope stays near 0.017 forever, so for a long enough horizon UCB1 wins.
- **Thompson sampling** has the lowest regret at every checkpoint and grows by only 6 over the last 3,000 steps.

### Step 5: is the growth really logarithmic?

If R_T ≈ C ln T, then R_T / ln T should level off. For a linear-regret algorithm it keeps rising.

```python
for name in ["eps=0.1", "UCB1", "Thompson"]:
    c = curves[name]
    print(f"{name:>9}: " + "  ".join(f"{c[t - 1] / math.log(t):5.1f}" for t in [500, 1000, 2000, 5000]))
```

```text
  eps=0.1:   4.9    6.3    8.7   14.1
     UCB1:   7.8   11.5   16.0   22.3
 Thompson:   4.1    4.5    4.7    4.9
```

Thompson sampling's ratio has almost levelled off. UCB1's is still rising at T = 5,000: with gaps as small as 0.1, its bound 8 ln T / Δ is large, and the logarithmic regime starts late. This is a useful lesson in reading theory: a regret bound tells you the shape of the curve for large T, not which algorithm wins on your horizon.

## Use it

NumPy, SciPy and scikit-learn have no bandit module; production systems use dedicated libraries or a few lines like the ones above. Two checks make sure our pieces agree with trusted tools.

First, the posterior. After 7 successes and 3 failures from a Beta(1, 1) prior, our agent's state should be the Beta(8, 4) distribution that SciPy gives.

```python
from scipy import stats

ts = ThompsonBernoulli(1, seed=0)
for r in [1, 1, 0, 1, 1, 0, 1, 1, 0, 1]:
    ts.update(0, r)
post = stats.beta(ts.alpha[0], ts.beta[0])
print(f"alpha={ts.alpha[0]:.0f}, beta={ts.beta[0]:.0f}, mean={post.mean():.4f}, "
      f"95% interval=({post.ppf(0.025):.3f}, {post.ppf(0.975):.3f})")
```

```text
alpha=8, beta=4, mean=0.6667, 95% interval=(0.390, 0.891)
```

Second, probability matching. Thompson sampling should pull arm a with probability P(arm a is best | data). For two arms with posteriors Beta(8, 4) and Beta(5, 5), compute that probability by numerical integration with SciPy and compare it with how often the agent picks arm 0.

```python
from scipy import integrate

a_post, b_post = stats.beta(8, 4), stats.beta(5, 5)
# P(theta_0 > theta_1) = integral over x of pdf_0(x) * P(theta_1 < x)
p_best, _ = integrate.quad(lambda x: a_post.pdf(x) * b_post.cdf(x), 0, 1)

ts = ThompsonBernoulli(2, seed=0)
ts.alpha[:] = [8, 5]
ts.beta[:] = [4, 5]
picks = np.mean([ts.select() == 0 for _ in range(20_000)])
print(f"P(arm 0 is best) = {p_best:.4f}; Thompson picks arm 0 {picks:.4f} of the time")
```

```text
P(arm 0 is best) = 0.7951; Thompson picks arm 0 0.7933 of the time
```

The full module [`src/bandits.py`](src/bandits.py) has the same classes with input checks, and the tests in [`tests/test_bandits.py`](tests/test_bandits.py) check the incremental mean against `np.mean`, the UCB bonus formula, and that UCB1 and Thompson sampling beat greedy.

## Common mistakes

- **Greedy with all-zero estimates and `np.argmax`.** `argmax` returns the first maximum, so a greedy agent starting at zeros always pulls arm 0 first and, with 0/1 rewards, may never move. Break ties at random, or start with optimistic values (exercise 3).
- **Giving the environment and the agent the same seed.** Two generators created with `default_rng(0)` produce the same numbers. If the agent's random choice and the bandit's random reward come from identical streams, they are correlated and results are nonsense (an epsilon-greedy agent's exploration draw and the bandit's reward draw would be the same number, so exploring would always coincide with one particular reward). Use different seeds, or spawn independent streams with `np.random.SeedSequence(0).spawn(2)`.
- **Measuring with realized reward on a single run.** Random rewards hide the difference between algorithms. Average many runs and use pseudo-regret, which uses the true means.
- **Using UCB1's bonus with rewards outside [0, 1].** Hoeffding's inequality, and so the sqrt(2 ln t / n) bonus, assumes rewards in [0, 1]. Rescale rewards first, or the bonus is far too small or too large.
- **Constant ε forever.** Constant exploration means linear regret. Decay ε over time or use a method whose exploration shrinks on its own.
- **Assuming the world is stationary.** The sample mean weighs a reward from last year as much as one from today. If arm values drift (a headline goes stale), use a constant step size (exercise 2).

## Summary

- A k-armed bandit: repeatedly choose one of k actions with unknown mean rewards; the challenge is exploration versus exploitation.
- Regret R_T = Σ_a Δ(a) E[N_a(T)]: expected pulls of each bad arm, times its gap.
- Greedy and constant-ε epsilon-greedy have linear regret; the best possible is logarithmic (Lai and Robbins 1985).
- UCB1 pulls argmax Q(a) + sqrt(2 ln t / N_a), a bonus derived from Hoeffding's inequality, and has O(Σ ln T / Δ) regret.
- Thompson sampling samples from the Beta posterior of each arm and pulls the best sample; it picks each arm with the probability that it is best, and works very well in practice.
- When each visitor comes with features (age, device, time of day), the problem is a contextual bandit, for example LinUCB; that setting is outside this chapter's scope.

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md). Next: [11.2 Markov decision processes](../02-markov-decision-processes/README.md) adds states, so that actions also change what happens next.

## References

- Sutton, R. S., Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press. Chapter 2, "Multi-armed Bandits". http://incompleteideas.net/book/the-book-2nd.html
- Thompson, W. R. (1933). On the likelihood that one unknown probability exceeds another in view of the evidence of two samples. *Biometrika*, 25(3/4), 285–294. https://doi.org/10.2307/2332286
- Robbins, H. (1952). Some aspects of the sequential design of experiments. *Bulletin of the American Mathematical Society*, 58(5), 527–535. https://doi.org/10.1090/S0002-9904-1952-09620-8
- Lai, T. L., Robbins, H. (1985). Asymptotically efficient adaptive allocation rules. *Advances in Applied Mathematics*, 6(1), 4–22. https://doi.org/10.1016/0196-8858(85)90002-8
- Auer, P., Cesa-Bianchi, N., Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning*, 47, 235–256. https://doi.org/10.1023/A:1013689704352
- Agrawal, S., Goyal, N. (2012). Analysis of Thompson sampling for the multi-armed bandit problem. *Proceedings of the 25th Annual Conference on Learning Theory (COLT)*, PMLR 23:39.1–39.26.
- Chapelle, O., Li, L. (2011). An empirical evaluation of Thompson sampling. *Advances in Neural Information Processing Systems 24*.
- Lattimore, T., Szepesvári, C. (2020). *Bandit Algorithms*. Cambridge University Press. https://tor-lattimore.com/downloads/book/book.pdf
