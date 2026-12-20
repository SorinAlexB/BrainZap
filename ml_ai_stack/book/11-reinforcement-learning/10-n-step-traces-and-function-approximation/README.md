# 11.10 n-step methods, eligibility traces and function approximation

> Track: **Deep** · Time: ~90 min · Prerequisites: [11.4 Monte Carlo and temporal-difference learning](../04-monte-carlo-and-td/README.md), [11.5 Q-learning and DQN](../05-q-learning-and-dqn/README.md), [6.2 Linear regression](../../06-classical-ml/02-linear-regression/README.md)
>
> You will be able to: implement n-step TD and find the best n and step size on the random walk, compute λ-returns and show that offline TD(λ) with accumulating traces equals the offline λ-return update, explain why online accumulating traces diverge at large steps and how replacing traces fix it, approximate values with state aggregation and compare gradient Monte Carlo with semi-gradient TD, control Mountain Car with tile coding and SARSA(λ), and reproduce the deadly triad on Baird's counterexample along with the gradient-TD method that survives it.

**Origin.** n-step and λ-return methods are [Sutton 1988](#references), whose TD(λ) introduced eligibility traces as the efficient "backward view". Watkins (1989) gave the λ-return its name; the forward/backward equivalence is in [Sutton and Barto 2018](#references), chapter 12, and replacing traces are [Singh and Sutton 1996](#references). Tile coding (CMAC) is [Albus 1975](#references); the Mountain Car task is [Moore 1990](#references). The divergence of off-policy TD with function approximation is [Baird 1995](#references) and [Tsitsiklis and Van Roy 1997](#references); gradient-TD methods such as TDC are [Sutton et al. 2009](#references). Sutton and Barto's *Reinforcement Learning: An Introduction* (2nd ed., 2018) covers all of this in chapters 7, 9, 10, 11 and 12; this chapter rebuilds their key experiments in code you can run.

## Why this matters

The tabular methods of [11.4](../04-monte-carlo-and-td/README.md) and [11.5](../05-q-learning-and-dqn/README.md) pick one of two extremes: one-step TD or full Monte Carlo returns. The best methods sit between them, and every modern agent uses some version of that middle ground: n-step returns in DQN variants such as Rainbow, λ-returns in generalised advantage estimation for PPO ([11.7](../07-actor-critic-and-ppo/README.md)), and traces in classic control. Function approximation is what lets RL leave tiny tables, and its failure mode, the deadly triad of off-policy learning, bootstrapping and approximation, is the reason DQN needs a target network and replay. Understanding it on a seven-state example makes those design choices obvious.

## Intuition

A one-step TD update trusts the current estimate of the next state immediately; Monte Carlo waits until the end of the episode and trusts nothing. n-step methods wait n steps, and λ-returns average over every n with geometrically decaying weights. Eligibility traces do the same thing incrementally: every state keeps a fading memory of being visited, and each new TD error is credited to recent states in proportion to that memory. With function approximation, an update to one state changes the values of similar states, which is the point (generalisation) and also the danger (an update made for the wrong distribution of states can feed on itself).

```mermaid
flowchart LR
  td0[One-step TD:<br/>bootstrap now]:::service -->|"wait n steps"| nstep[n-step TD]:::service
  nstep -->|"average all n,<br/>weights λ^(n-1)"| lret[λ-return<br/>forward view]:::service
  lret -->|"same updates,<br/>computed online"| traces[Eligibility traces<br/>backward view]:::service
  mc[Monte Carlo:<br/>wait for the end]:::service -->|"λ = 1"| lret
  traces --> fa{"Values in a table<br/>or a function?"}
  fa -->|"table"| exact[Each state<br/>learned separately]:::data
  fa -->|"features: aggregation,<br/>tiles, networks"| gen[Generalise across<br/>similar states]:::data
  gen -->|"on-policy"| ok[Semi-gradient TD<br/>converges near the best fit]:::data
  gen -->|"off-policy + bootstrapping"| triad[Deadly triad:<br/>weights can diverge]:::risk
  triad -->|"gradient-TD (TDC),<br/>target networks"| fix[Stable learning]:::data
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

n-step returns and λ-returns interpolate between TD and Monte Carlo, traces compute them online, and function approximation generalises at the risk of divergence when learning off-policy with bootstrapped targets.

## The idea, precisely

**n-step return.** $G_{t:t+n} = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n-1}R_{t+n} + \gamma^n V(S_{t+n})$, or the full return if the episode ends first. n-step TD updates $V(S_t) \leftarrow V(S_t) + \alpha(G_{t:t+n} - V(S_t))$ once $t + n$ has been observed.

**λ-return.** $G_t^\lambda = (1-\lambda)\sum_{n=1}^{T-t-1}\lambda^{n-1}G_{t:t+n} + \lambda^{T-t-1}G_t$. $\lambda = 0$ gives one-step TD, $\lambda = 1$ Monte Carlo.

**TD(λ) with traces.** Keep a trace $z$ per state (or weight). Each step: $\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$; decay $z \leftarrow \gamma\lambda z$; then *accumulate* $z(S_t) \mathrel{+}= 1$ or *replace* $z(S_t) = 1$; update $V \leftarrow V + \alpha\delta_t z$. If the updates are summed and applied at the end of the episode, accumulating TD(λ) equals the offline λ-return update exactly.

**Linear function approximation.** $\hat v(s, w) = w^\top x(s)$ for a feature vector $x(s)$. Gradient Monte Carlo, $w \leftarrow w + \alpha(G_t - \hat v(S_t, w))x(S_t)$, is true stochastic gradient descent on the value error and converges to the best fit weighted by the on-policy state distribution $\mu$. Semi-gradient TD(0) replaces $G_t$ with $R_{t+1} + \gamma\hat v(S_{t+1}, w)$ and ignores that the target depends on $w$; on-policy it converges to the TD fixed point, whose error is at most $\frac{1}{1-\gamma}$ times the best possible.

**State aggregation and tile coding.** Aggregation gives each group of states one weight (a one-hot feature for the group). Tile coding overlays several offset grids; a state activates one tile per grid, so $x(s)$ is binary with exactly one active feature per tiling, generalising to nearby states and resolving finer than any single grid.

**The deadly triad.** Function approximation, bootstrapping and off-policy training together can make semi-gradient TD diverge, even when the true values are representable. Gradient-TD methods such as TDC minimise the projected Bellman error with a second set of weights $h$ and converge off-policy.

## Build it

The code is in [`src/rl_traces.py`](src/rl_traces.py). Every environment is small enough that its true values are known exactly.

### Step 1: n-step TD on the 19-state random walk

States 1 to 19, start in the middle, move left or right at random; leaving on the left pays −1, on the right +1. Measure the RMS error of the values over the first 10 episodes, averaged over 50 runs, for several n and step sizes α.

```python
import numpy as np
from rl_traces import *

alphas = [0.1, 0.2, 0.4, 0.6, 0.8]
print("n \\ alpha  " + "  ".join(f"{a:5.1f}" for a in alphas))
for n in [1, 2, 4, 8, 16]:
    errs = [np.mean([n_step_td(n, a, seed=s)[0] for s in range(50)]) for a in alphas]
    print(f"{n:9d}  " + "  ".join(f"{e:5.3f}" for e in errs))
```

Expected output:

```text
n \ alpha    0.1    0.2    0.4    0.6    0.8
        1  0.506  0.472  0.414  0.370  0.349
        2  0.470  0.407  0.315  0.283  0.323
        4  0.414  0.326  0.271  0.315  0.395
        8  0.351  0.286  0.326  0.402  0.482
       16  0.326  0.332  0.426  0.505  0.572
```

One-step TD (n = 1) is slow: information about the exit travels back one state per visit. Long n learns fast at small α but becomes noisy at large α, since its targets are close to full returns. The best errors are at intermediate n (4 here) with a moderate step size. The best n depends on the problem and on α, which is one reason to average over all n at once.

### Step 2: λ-returns and traces

The λ-return update (forward view) needs the whole episode. TD(λ) with traces (backward view) computes the same thing step by step. Check that the two agree when applied offline, then run online TD(λ).

```python
rng = np.random.default_rng(0)
states, rewards = random_walk_episode(rng)
V0 = np.r_[0, np.random.default_rng(1).normal(0, 0.1, 19), 0]
forward = offline_lambda_return_update(states, rewards, V0, lam=0.8, alpha=0.1)
backward = offline_td_lambda_update(states, rewards, V0, lam=0.8, alpha=0.1)
print(f"episode of {len(rewards)} steps; max difference forward vs backward: {np.abs(forward - backward).max():.1e}")

def fmt(e):
    return "  diverge" if not np.isfinite(e) or e > 1 else f"{e:9.3f}"

for trace in ["accumulating", "replacing"]:
    print(f"\nonline TD(lambda), {trace} traces")
    print("lambda \\ alpha " + "".join(f"{a:9.1f}" for a in [0.1, 0.2, 0.4, 0.6]))
    for lam in [0.0, 0.4, 0.8, 0.9, 0.95]:
        with np.errstate(all="ignore"):
            errs = [np.mean([td_lambda(lam, a, seed=s, trace=trace)[0] for s in range(50)]) for a in [0.1, 0.2, 0.4, 0.6]]
        print(f"{lam:14.2f} " + "".join(fmt(e) for e in errs))
```

Expected output:

```text
episode of 96 steps; max difference forward vs backward: 5.6e-16

online TD(lambda), accumulating traces
lambda \ alpha       0.1      0.2      0.4      0.6
          0.00     0.506    0.472    0.414    0.370
          0.40     0.481    0.426    0.337    0.284
          0.80     0.397    0.304    0.283    0.362
          0.90     0.346    0.298    0.412    0.622
          0.95     0.341    0.393    0.708  diverge

online TD(lambda), replacing traces
lambda \ alpha       0.1      0.2      0.4      0.6
          0.00     0.506    0.472    0.414    0.370
          0.40     0.485    0.432    0.346    0.290
          0.80     0.439    0.357    0.266    0.270
          0.90     0.416    0.330    0.269    0.299
          0.95     0.404    0.323    0.289    0.334
```

The forward and backward views give identical updates to machine precision; traces are just the efficient way to compute λ-returns. Online, the picture resembles step 1 with λ in place of n: intermediate λ around 0.8 does best. With accumulating traces, high λ and a large step diverge: a state visited several times in a row builds a trace above 1, and the update overshoots. Replacing traces cap each state's trace at 1 and stay stable everywhere in this table.

### Step 3: function approximation with state aggregation

A 1,000-state walk with jumps of up to 100 states is too big to learn state by state from a few thousand episodes. Give the value function only 10 weights, one per group of 100 states, and compare gradient Monte Carlo with semi-gradient TD(0).

```python
true = big_walk_true_values()
mu = state_distribution()
w_mc = gradient_mc_aggregation(3000, alpha=5e-4)
w_td = semi_gradient_td_aggregation(3000, alpha=5e-3)
groups_true = [true[1 + 100 * g: 101 + 100 * g].mean() for g in range(10)]
print("group:       " + " ".join(f"{g:6d}" for g in range(10)))
print("true (mean): " + " ".join(f"{v:6.2f}" for v in groups_true))
print("gradient MC: " + " ".join(f"{v:6.2f}" for v in w_mc))
print("semi-grad TD:" + " ".join(f"{v:6.2f}" for v in w_td))
print(f"value error (root, weighted by visits): MC {ve(w_mc, true, mu):.3f}, TD {ve(w_td, true, mu):.3f}")
```

Expected output:

```text
group:            0      1      2      3      4      5      6      7      8      9
true (mean):  -0.85  -0.66  -0.47  -0.28  -0.09   0.09   0.28   0.47   0.66   0.85
gradient MC:  -0.81  -0.64  -0.49  -0.31  -0.06   0.11   0.25   0.45   0.63   0.81
semi-grad TD: -0.69  -0.48  -0.28  -0.12   0.01   0.13   0.26   0.40   0.54   0.72
value error (root, weighted by visits): MC 0.060, TD 0.124
```

Ten weights describe a thousand states as a staircase. Gradient Monte Carlo lands close to the average true value in each group, the best the staircase can do. Semi-gradient TD is biased toward zero, most of all in the groups next to the exits: its targets bootstrap from neighbouring groups' estimates, and the TD fixed point is not the least-squares fit. TD's advantage in practice is speed and online learning; its price under approximation is this asymptotic bias, bounded but real.

### Step 4: tile coding and SARSA(λ) on Mountain Car

An underpowered car in a valley must rock back and forth to reach the hilltop. The state is continuous (position, velocity); tile coding with 8 offset 8×8 grids turns it into 8 active binary features per action.

```python
for lam in [0.0, 0.9]:
    runs = [sarsa_lambda_mountain_car(50, lam=lam, seed=s) for s in range(3)]
    mean = np.mean(runs, axis=0)
    print(f"lambda {lam}: steps per episode (mean of 3 runs) at episodes 1, 5, 10, 25, 50: "
          + ", ".join(f"{mean[i]:.0f}" for i in [0, 4, 9, 24, 49]))
```

Expected output:

```text
lambda 0.0: steps per episode (mean of 3 runs) at episodes 1, 5, 10, 25, 50: 1837, 438, 255, 205, 151
lambda 0.9: steps per episode (mean of 3 runs) at episodes 1, 5, 10, 25, 50: 1691, 325, 229, 102, 114
```

The first episode takes nearly two thousand steps (the agent tries everything, guided only by optimistic initial values); within 50 episodes it reaches the top in one to two hundred. Traces speed this up: with λ = 0.9 each reward of −1 updates every recently visited tile, so the swing-back strategy propagates through the state space faster than with one-step SARSA.

### Step 5: the deadly triad on Baird's counterexample

Seven states, eight weights, all rewards zero, so the true values are zero and representable (all weights zero). The behaviour policy mostly jumps to the six upper states; the target policy always goes to the lower state. Learn off-policy with importance sampling.

```python
for method in ["semi_gradient_td", "tdc"]:
    err = baird(method, steps=5000)
    print(f"{method:17} RMS value error at steps 1, 100, 1000, 2000, 5000: "
          + ", ".join(f"{err[i]:.3g}" for i in [0, 99, 999, 1999, 4999]))
```

Expected output:

```text
semi_gradient_td  RMS value error at steps 1, 100, 1000, 2000, 5000: 5.32, 19.3, 599, 8.39e+03, 1.57e+07
tdc               RMS value error at steps 1, 100, 1000, 2000, 5000: 5.32, 11.3, 1.5, 0.315, 0.0827
```

Semi-gradient TD diverges: the value error grows without bound although a perfect solution exists. Each of the three ingredients is harmless alone (on-policy, Monte Carlo targets, or a table would all converge); together, updates made on the behaviour policy's state distribution keep pushing the shared weight up. TDC, which follows the gradient of the projected Bellman error with an extra set of weights, converges toward zero. Deep RL uses other fixes for the same problem: target networks and replay in DQN ([11.5](../05-q-learning-and-dqn/README.md)), clipped importance ratios in V-trace and PPO.

## Use it

Function approximation in practice usually means a neural network, but tile coding and linear methods remain the fastest baseline for low-dimensional control. scikit-learn's `SGDRegressor` with `partial_fit` is a semi-gradient TD learner if you hand it bootstrapped targets; here it fits tile-coded features to the true values of the 1,000-state walk, the best any linear method can reach with those features:

```python
from sklearn.linear_model import SGDRegressor
def tiles_1d(s, tilings=4, width=200):
    x = np.zeros(tilings * 7)
    for t in range(tilings):
        x[t * 7 + (s - 1 + t * width // tilings) // width] = 1
    return x
X = np.array([tiles_1d(s) for s in range(1, 1001)])
reg = SGDRegressor(alpha=0, learning_rate="constant", eta0=0.01, max_iter=200, tol=None, random_state=0)
reg.fit(X, true[1:], sample_weight=mu[1:] * 1000)
print(f"tile-coded linear fit, value error {np.sqrt(np.sum(mu[1:] * (reg.predict(X) - true[1:]) ** 2)):.3f}")
```

Expected output:

```text
tile-coded linear fit, value error 0.028
```

Four overlapping tilings of width 200 resolve the values more finely than ten disjoint groups, with fewer weights per tiling. Libraries such as Gymnasium provide Mountain Car and classic control tasks; Stable-Baselines3 and CleanRL implement n-step and λ-return variants for deep agents.

## Common mistakes

- **Picking n or λ without tuning α together.** The best step size shrinks as n or λ grows; compare at each method's best α.
- **Accumulating traces with large steps.** Revisited states build traces above 1 and updates overshoot; use replacing or dutch traces, or smaller steps.
- **Forgetting to reset traces at episode boundaries.** Credit then leaks from one episode into the next.
- **Expecting semi-gradient TD to find the least-squares fit.** It converges to the TD fixed point, which can be noticeably worse under coarse features.
- **Combining off-policy learning, bootstrapping and approximation without a safeguard.** Use gradient-TD, target networks, or keep the behaviour close to the target policy.
- **Not dividing the step size by the number of active features.** With tile coding, α should be split across the tilings (α / tilings), or updates are tilings times too large.

## Summary

- n-step TD interpolates between one-step TD and Monte Carlo; intermediate n learns fastest on the random walk.
- The λ-return averages all n-step returns; TD(λ) with traces computes it online, and offline it is exactly equal.
- Accumulating traces can diverge at high λ and large steps; replacing traces stay stable.
- With state aggregation, gradient Monte Carlo finds the best staircase fit; semi-gradient TD converges to a biased fixed point.
- Tile coding makes continuous control linear; SARSA(λ) solves Mountain Car in a few dozen episodes.
- Off-policy + bootstrapping + approximation can diverge (Baird); TDC and target networks are the fixes.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Albus, J. S. (1975). A new approach to manipulator control: the cerebellar model articulation controller (CMAC). *Journal of Dynamic Systems, Measurement and Control*, 97(3), 220-227.
- Sutton, R. S. (1988). Learning to predict by the methods of temporal differences. *Machine Learning*, 3, 9-44.
- Moore, A. W. (1990). *Efficient Memory-based Learning for Robot Control*. PhD thesis, University of Cambridge.
- Baird, L. (1995). Residual algorithms: reinforcement learning with function approximation. *ICML 1995*.
- Singh, S. P., Sutton, R. S. (1996). Reinforcement learning with replacing eligibility traces. *Machine Learning*, 22, 123-158.
- Tsitsiklis, J. N., Van Roy, B. (1997). An analysis of temporal-difference learning with function approximation. *IEEE Transactions on Automatic Control*, 42(5), 674-690.
- Sutton, R. S., Maei, H. R., Precup, D., Bhatnagar, S., Silver, D., Szepesvári, C., Wiewiora, E. (2009). Fast gradient-descent methods for temporal-difference learning with linear function approximation. *ICML 2009*.
- Sutton, R. S., Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press. Chapters 7, 9-12. http://incompleteideas.net/book/the-book-2nd.html
