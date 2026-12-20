# 3.22 Markov chains and the Poisson process

> Track: **Deep** · Time: ~80 min · Prerequisites: [3.19 Conditional expectation and first-step analysis](../19-conditional-expectation/README.md), [2.7 Eigenvalues and eigenvectors](../../02-math-foundations/07-eigenvalues-and-eigenvectors/README.md), [3.5 Common distributions](../05-common-distributions/README.md)
>
> You will be able to: write a process as a transition matrix and compute n-step probabilities, find a stationary distribution as a left eigenvector or a linear system, check detailed balance and know when it holds, measure how fast a chain forgets its start with total-variation distance and the spectral gap, fix periodicity with a lazy chain, compute absorption probabilities and expected times with the fundamental matrix, implement PageRank, and simulate a Poisson process from exponential gaps.

**Origin.** Andrey Markov introduced chains of dependent trials in 1906 and applied them to the letters of Pushkin's *Eugene Onegin* in 1913. The convergence theorem for irreducible aperiodic chains is from the 1930s (Kolmogorov, Doeblin). Absorbing-chain formulas follow [Kemeny and Snell 1960](#references). PageRank is [Page, Brin, Motwani and Winograd 1999](#references). Mixing times and the spectral gap follow [Levin and Peres 2017](#references). The Poisson process goes back to Poisson (1837) and to Erlang's telephone-traffic work (1909). The chapter follows [Blitzstein and Hwang 2019](#references), chapters 11 and 13, and checks every formula against simulation and, for PageRank, against NetworkX.

## Why this matters

Markov chains are everywhere in ML. An n-gram language model is a Markov chain over tokens, and a transformer sampling one token at a time is a Markov chain over its context window. Markov decision processes ([11.2](../../11-reinforcement-learning/02-markov-decision-processes/README.md)) are Markov chains with actions. MCMC ([7.8](../../07-statistical-learning-theory/08-mcmc/README.md)) builds a chain whose stationary distribution is the posterior, and its correctness rests on detailed balance and its speed on mixing. PageRank and random-walk node embeddings rank and embed graphs. User funnels (visit, cart, checkout, purchase or leave) are absorbing chains, and request arrivals in a serving system are modelled as Poisson processes for capacity planning ([15](../../15-system-design/README.md)).

## Intuition

A Markov chain forgets everything but where it is now: the next step depends only on the current state. Run it long enough and, if it can reach every state and does not cycle, the fraction of time in each state settles to a fixed distribution regardless of where it started. How long "long enough" is depends on the second largest eigenvalue of the transition matrix. Some states may be traps (absorbing), and then the questions become where it ends up and how long it takes, which first-step analysis turns into one matrix inverse.

```mermaid
flowchart TD
  P([Transition matrix P<br/>rows sum to 1]):::client --> ask{"Question"}
  ask -->|"where after n steps?"| pow[Row of P^n]:::service
  ask -->|"long-run share of time?"| stat[Stationary π: π P = π]:::service
  ask -->|"how fast does it settle?"| mix[TV distance vs t<br/>spectral gap 1 − λ2]:::service
  ask -->|"where does it get trapped, when?"| abs[Fundamental matrix N = I − Q inverse<br/>times N1, probabilities NR]:::service
  stat --> db[Detailed balance π_i P_ij = π_j P_ji<br/>basis of MCMC]:::data
  stat --> pr[PageRank: π of a damped web walk]:::data
  mix -->|"periodic chain"| osc[Never converges: oscillates]:::risk
  stat -->|"reducible chain"| many[Many stationary distributions;<br/>start matters]:::risk
  osc -->|"make it lazy"| mix
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Four questions about a chain, each answered by a piece of linear algebra; periodicity and reducibility are the two ways the long-run answer breaks.

## The idea, precisely

**Markov property and transitions.** $P(X_{t+1} = j \mid X_t = i, X_{t-1}, \dots) = P_{ij}$. The distribution after $t$ steps is the row vector $\mu_0 P^t$; $(P^t)_{ij}$ is the $t$-step transition probability (Chapman-Kolmogorov).

**Stationary distribution.** $\pi P = \pi$, $\sum_i \pi_i = 1$: a left eigenvector of $P$ for eigenvalue 1. If the chain is *irreducible* (every state reaches every other) it is unique, and the long-run fraction of time in state $i$ is $\pi_i$. If it is also *aperiodic*, $\mu_0 P^t \to \pi$ from any start.

**Detailed balance (reversibility).** If $\pi_i P_{ij} = \pi_j P_{ji}$ for all $i, j$, then $\pi$ is stationary (sum both sides over $i$). The simple random walk on an undirected graph is reversible with $\pi_i \propto \deg(i)$. Metropolis-Hastings is designed to satisfy detailed balance for a target $\pi$.

**Mixing.** The total-variation distance $\|\mu_0 P^t - \pi\|_{TV} = \tfrac12 \sum_i |(\mu_0 P^t)_i - \pi_i|$ decays roughly like $|\lambda_2|^t$, where $\lambda_2$ is the second largest eigenvalue in modulus; the *spectral gap* $1 - |\lambda_2|$ sets the relaxation time $\approx 1/\text{gap}$. A periodic chain has another eigenvalue of modulus 1 and never converges; the lazy chain $\tfrac12(I + P)$ fixes it.

**Absorbing chains.** Order the states as transient then absorbing: $P = \begin{pmatrix} Q & R \\ 0 & I \end{pmatrix}$. The fundamental matrix $N = (I - Q)^{-1}$ counts expected visits; the expected steps to absorption are $N\mathbf 1$ and the absorption probabilities are $NR$. These are the first-step equations of [3.19](../19-conditional-expectation/README.md) solved all at once.

**PageRank.** With link matrix $T$ (each page splits its vote among its out-links; dangling pages link everywhere) and damping $d$, the Google matrix $G = dT + (1-d)\tfrac1n \mathbf{1}\mathbf{1}^\top$ is irreducible and aperiodic, and PageRank is its stationary distribution.

**Poisson process.** Arrivals with independent Exponential($\lambda$) gaps; the count in any interval of length $s$ is Poisson($\lambda s$), and counts in disjoint intervals are independent. It is the continuous-time Markov chain that only ever counts up.

## Build it

The code is in [`src/markov_chains.py`](src/markov_chains.py).

### Step 1: transitions and the stationary distribution

A user is active (0), idle (1) or dormant (2) each week. Compute where a user who is active now will be after 1 and 20 weeks, the stationary distribution two ways, and the long-run fraction of weeks from one long simulation.

```python
import numpy as np
from markov_chains import *

P = np.array([[0.90, 0.08, 0.02],
              [0.30, 0.60, 0.10],
              [0.20, 0.30, 0.50]])
print("after 1 week :", n_step(P, 1)[0])
print("after 20     :", n_step(P, 20)[0].round(4), "  from dormant:", n_step(P, 20)[2].round(4))
print("eigenvector  :", stationary_eig(P).round(4), "  linear solve:", stationary_solve(P).round(4))
x = simulate_chain(P, start=0, steps=200_000)
print("simulated time share:", (np.bincount(x) / len(x)).round(4))
```

Expected output:

```text
after 1 week : [0.9  0.08 0.02]
after 20     : [0.7328 0.1983 0.069 ]   from dormant: [0.7326 0.1983 0.069 ]
eigenvector  : [0.7328 0.1983 0.069 ]   linear solve: [0.7328 0.1983 0.069 ]
simulated time share: [0.7367 0.1959 0.0675]
```

After 20 weeks the start no longer matters: both rows equal π. The simulated time share agrees with π to about two decimals; successive states are correlated, so a chain needs more steps than independent draws for the same accuracy.

### Step 2: detailed balance

A random walk on a small undirected graph satisfies detailed balance with π proportional to degree. A chain that prefers to go round a triangle clockwise has a uniform stationary distribution but is not reversible.

```python
A = np.array([[0, 1, 1, 0, 0], [1, 0, 1, 1, 0], [1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [0, 0, 0, 1, 0]])
W = random_walk(A)
pi = stationary_solve(W)
print("walk pi      :", pi.round(4), "  degree / 2|E|:", (A.sum(1) / A.sum()).round(4), "  reversible:", is_reversible(W, pi))
C = np.array([[0, 0.8, 0.2], [0.2, 0, 0.8], [0.8, 0.2, 0]])
print("clockwise pi :", stationary_solve(C).round(4), "  reversible:", is_reversible(C, stationary_solve(C)))
print("weekly chain reversible:", is_reversible(P, stationary_solve(P)))
```

Expected output:

```text
walk pi      : [0.1667 0.25   0.25   0.25   0.0833]   degree / 2|E|: [0.1667 0.25   0.25   0.25   0.0833]   reversible: True
clockwise pi : [0.3333 0.3333 0.3333]   reversible: False
weekly chain reversible: False
```

Detailed balance is sufficient for stationarity, not necessary: the clockwise chain is stationary at uniform with a net flow round the cycle. MCMC samplers enforce detailed balance because it is a local condition that is easy to check for each proposed move.

### Step 3: mixing, the spectral gap, and periodicity

Track the total-variation distance to π over time for four chains: the weekly chain, the graph walk, a deterministic 6-cycle, and its lazy version.

```python
cycle = np.roll(np.eye(6), 1, axis=1)
for M, name in [(P, "weekly"), (W, "graph walk"), (cycle, "6-cycle"), (lazy(cycle), "lazy 6-cycle")]:
    tv = mixing_curve(M, 0, 30)
    print(f"{name:12s} gap {abs(spectral_gap(M)):.3f}   TV at t=0,1,2,5,10,20,30: {tv[[0, 1, 2, 5, 10, 20, 30]].round(3)}")
```

Expected output:

```text
weekly       gap 0.366   TV at t=0,1,2,5,10,20,30: [0.267 0.167 0.105 0.027 0.003 0.    0.   ]
graph walk   gap 0.232   TV at t=0,1,2,5,10,20,30: [0.833 0.5   0.25  0.108 0.028 0.002 0.   ]
6-cycle      gap 0.000   TV at t=0,1,2,5,10,20,30: [0.833 0.833 0.833 0.833 0.833 0.833 0.833]
lazy 6-cycle gap 0.134   TV at t=0,1,2,5,10,20,30: [0.833 0.667 0.5   0.292 0.158 0.038 0.009]
```

A larger spectral gap means faster mixing: the weekly chain (gap 0.37) is within 0.003 of π after 10 steps, the graph walk (0.23) after 20, the lazy cycle (0.13) needs about 30. The plain cycle has gap 0 and its distance never moves, because it is periodic; holding with probability 1/2 makes it aperiodic and it converges.

### Step 4: an absorbing chain, a purchase funnel

States: home (0), product (1), cart (2), checkout (3), and the absorbing purchase (4) and leave (5). Compute, from each page, the expected number of page views before the session ends and the probability of a purchase; then check the home-page numbers by simulating 2,000 sessions.

```python
F = np.array([[.3, .5, 0, 0, 0, .2],
              [.3, .2, .3, 0, 0, .2],
              [0, .3, .1, .4, 0, .2],
              [0, 0, .2, 0, .6, .2],
              [0, 0, 0, 0, 1, 0],
              [0, 0, 0, 0, 0, 1]])
steps, B, transient = absorbing(F, [4, 5])
for s, t, b in zip(["home", "product", "cart", "checkout"], steps, B):
    print(f"from {s:8s}: expected steps {t:.2f}   P(purchase) {b[0]:.3f}")
ends = []
for seed in range(2000):
    path = simulate_chain(F, 0, 200, seed=seed)
    k = int(np.argmax((path == 4) | (path == 5)))
    ends.append((k, path[k]))
ends = np.array(ends)
print(f"simulated from home: steps {ends[:, 0].mean():.2f}   P(purchase) {(ends[:, 1] == 4).mean():.3f}")
```

Expected output:

```text
from home    : expected steps 4.34   P(purchase) 0.132
from product : expected steps 4.08   P(purchase) 0.184
from cart    : expected steps 3.20   P(purchase) 0.360
from checkout: expected steps 1.64   P(purchase) 0.672
simulated from home: steps 4.31   P(purchase) 0.122
```

One matrix inverse answers both questions for every starting page, and the simulation agrees with the home-page row within sampling error (the standard error of 2,000 sessions is about 0.008). The funnel makes the business question concrete: from the cart, only about a third of sessions buy, and the matrix tells you which transition to improve (exercise 3).

### Step 5: PageRank

Six pages, where page 5 has no in-links and page 3 links only to page 2. Compute PageRank with damping 0.85 and 0.5.

```python
L = np.zeros((6, 6))
for i, j in [(0, 1), (0, 2), (1, 2), (2, 0), (3, 2), (4, 2), (4, 3), (5, 4)]:
    L[i, j] = 1
print("d=0.85:", pagerank(L, 0.85).round(3))
print("d=0.50:", pagerank(L, 0.50).round(3))
```

Expected output:

```text
d=0.85: [0.342 0.17  0.372 0.045 0.046 0.025]
d=0.50: [0.234 0.142 0.301 0.115 0.125 0.083]
```

Pages 0 and 2, which link to each other and collect most links, take about 70% of the rank at d = 0.85. Lower damping teleports more often and flattens the ranking towards uniform; page 5, with no in-links, gets only the teleport share (1 − d)/n.

## Use it

NetworkX implements PageRank and many other chain computations on graphs; a Poisson process is a cumulative sum of exponential gaps.

```python
import networkx as nx

G = nx.DiGraph()
G.add_nodes_from(range(6))
G.add_edges_from([(0, 1), (0, 2), (1, 2), (2, 0), (3, 2), (4, 2), (4, 3), (5, 4)])
pr = nx.pagerank(G, alpha=0.85)
print("networkx:", np.array([pr[i] for i in range(6)]).round(3))
arrivals = poisson_process(rate=3.0, horizon=10_000)
counts = np.histogram(arrivals, bins=10_000, range=(0, 10_000))[0]
print(f"Poisson process: rate {len(arrivals) / 10_000:.3f}, mean gap {np.diff(arrivals).mean():.3f}, "
      f"count mean {counts.mean():.3f} var {counts.var():.3f}")
```

Expected output:

```text
networkx: [0.342 0.17  0.372 0.045 0.046 0.025]
Poisson process: rate 3.021, mean gap 0.331, count mean 3.021 var 3.039
```

NetworkX gives the same ranks. The Poisson process has rate 3, mean gap 1/3, and per-unit counts with mean equal to variance, the signature of a Poisson distribution; real request logs usually show variance above the mean (bursts), which is the first thing to check before trusting a Poisson capacity model.

## Common mistakes

- **Multiplying on the wrong side.** Distributions are row vectors: μ_{t+1} = μ_t P. The stationary distribution is a *left* eigenvector (an eigenvector of Pᵀ).
- **Assuming convergence for a periodic or reducible chain.** Check irreducibility and aperiodicity, or add laziness or teleportation (as PageRank does).
- **Treating samples from a chain as independent.** Correlation inflates the variance of time averages; use the effective sample size of [7.8](../../07-statistical-learning-theory/08-mcmc/README.md).
- **Believing stationarity implies reversibility.** Detailed balance is sufficient, not necessary (step 2).
- **Forgetting dangling nodes in PageRank.** A page with no out-links makes the link matrix non-stochastic; spread its rank uniformly.
- **Modelling bursty arrivals as Poisson.** Compare the variance of counts with the mean first.

## Summary

- A Markov chain is a transition matrix P; t-step probabilities are P^t and distributions evolve as μP.
- Irreducible chains have a unique stationary π (πP = π); aperiodic ones converge to it from anywhere.
- Detailed balance π_i P_ij = π_j P_ji implies stationarity and is the design rule for MCMC.
- Convergence speed is set by the spectral gap; periodicity gives gap 0, and laziness fixes it.
- Absorbing chains: N = (I − Q)⁻¹, expected steps N1, absorption probabilities NR.
- PageRank is the stationary distribution of a damped random surfer; a Poisson process has exponential gaps and Poisson counts.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Markov, A. A. (1913). An example of statistical investigation of the text *Eugene Onegin* concerning the connection of samples in chains. English translation in *Science in Context*, 19(4), 591-600 (2006).
- Kemeny, J. G., Snell, J. L. (1960). *Finite Markov Chains*. Van Nostrand.
- Page, L., Brin, S., Motwani, R., Winograd, T. (1999). The PageRank citation ranking: bringing order to the web. Stanford InfoLab technical report.
- Levin, D. A., Peres, Y. (2017). *Markov Chains and Mixing Times*, 2nd ed. American Mathematical Society.
- Blitzstein, J. K., Hwang, J. (2019). *Introduction to Probability*, 2nd ed. CRC Press. Chapters 11 (Markov chains) and 13 (Poisson processes). https://projects.iq.harvard.edu/stat110
- Norris, J. R. (1997). *Markov Chains*. Cambridge University Press.
