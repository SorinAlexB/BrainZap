# 11.5 Q-learning and deep Q-networks

> Track: **Core** · Time: ~80 min · Prerequisites: [11.4 Monte Carlo and temporal-difference learning](../04-monte-carlo-and-td/README.md), [8.4 An autograd engine from scratch](../../08-deep-learning-core/04-autograd-from-scratch/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md)
>
> You will be able to: write the Q-learning update, explain why it is off-policy and how that changes its behaviour on the cliff compared with SARSA, and build a small DQN with a replay buffer and a target network, checking it against known optimal values.

**Origin.** Q-learning is from Christopher Watkins's PhD thesis ([Watkins 1989](#references)); Watkins and Dayan ([1992](#references)) published the convergence proof. The deep version, DQN, is from Mnih et al. ([2015](#references)), who trained one network with the same settings to play 49 Atari games from pixels; it adds two stabilisers, experience replay and a target network (replay itself comes from [Lin 1992](#references)).

## Why this matters

SARSA ([11.4](../04-monte-carlo-and-td/README.md)) learns the value of the policy it is following, exploration and all. Often you want something else: learn the best policy while behaving some other way, for example from old logs (with care: [11.9](../09-offline-rl/README.md) shows what goes wrong when the logs never try some actions), from a human demonstrator, or from a cautious exploring agent. Q-learning does that with a one-word change to SARSA's target. Deep Q-learning then lets the table become a neural network, so states can be images or sensor vectors. The same ideas, bootstrapped targets, off-policy data, replay, and slowly moving targets, appear again in offline RL ([11.9](../09-offline-rl/README.md)) and in the value heads of policy methods ([11.7](../07-actor-critic-and-ppo/README.md)).

## Intuition

A hiker walks along a cliff edge. Two ways to judge the edge route:

- "How good is the edge route for someone who sometimes stumbles?" This is SARSA's question. Stumbles are part of the walk, so the edge looks risky.
- "How good is the edge route for someone who walks it perfectly?" This is Q-learning's question. The agent may still stumble while learning, but the value it estimates assumes the best action from here on.

Both agents keep exploring with the same ε-greedy rule. What differs is the target of the update:

| | target for Q(S, A) | question answered | on or off policy |
| --- | --- | --- | --- |
| SARSA | R + γ Q(S′, A′), A′ the action actually taken | value of the ε-greedy policy | on |
| Q-learning | R + γ max over a′ of Q(S′, a′) | value of the greedy policy | off |

The result on the cliff is a trade: Q-learning finds the shortest path but falls off while exploring, so its reward during learning is worse; SARSA takes the longer safe path and does better while learning.

## The idea, precisely

### The Bellman optimality equation for q

From [11.2](../02-markov-decision-processes/README.md), the optimal action-value function satisfies

```text
q*(s, a) = E[ R_{t+1} + γ max_{a'} q*(S_{t+1}, a') | S_t = s, A_t = a ]
```

Q-learning treats the right-hand side as a target and moves Q toward a sample of it:

```text
δ_t = R_{t+1} + γ max_{a'} Q(S_{t+1}, a') − Q(S_t, A_t)
Q(S_t, A_t) ← Q(S_t, A_t) + α δ_t
```

with the max over the terminal state defined as 0. The action A_t can come from any behaviour policy, as long as every state-action pair keeps being tried. With a table, step sizes that satisfy Σ α = ∞ and Σ α² < ∞, and every pair visited infinitely often, Q converges to q* with probability 1 ([Watkins and Dayan 1992](#references)). The behaviour policy does not need to converge to anything; that is what "off-policy" buys.

Worked example. Suppose Q(s, ·) = [1, 3] and the agent took action 1 and got R = −1, landing in s′ with Q(s′, ·) = [2, 5]. With γ = 0.9 and α = 0.5, the Q-learning target is −1 + 0.9 × 5 = 3.5, so Q(s, 1) moves from 3 to 3 + 0.5 × (3.5 − 3) = 3.25. If SARSA's next action had been the exploratory action 0, its target would be −1 + 0.9 × 2 = 0.8 and Q(s, 1) would drop to 1.9. Exercise 1 asks you to code this.

### From a table to a network: DQN

When states are too many or continuous, replace the table by a network Q_θ(s, ·) that outputs one value per action. Treat the Q-learning target as a regression label and minimise

```text
L(θ) = E_{(s,a,r,s',d) ~ D} [ ( y − Q_θ(s, a) )² ],     y = r + γ (1 − d) max_{a'} Q_θ⁻(s', a')
```

where d = 1 if s′ is a true terminal state, and the target y is treated as a constant: no gradient flows through it (this is called a semi-gradient method). Without care this is unstable: Sutton and Barto call function approximation, bootstrapping and off-policy data together the "deadly triad", which can make learning diverge. DQN adds two stabilisers:

1. **Experience replay.** Store transitions (s, a, r, s′, d) in a buffer D and train on random minibatches from it. Consecutive transitions from one episode are strongly correlated; shuffling them makes minibatches look closer to independent samples, and each transition is reused many times.
2. **Target network.** y uses a copy θ⁻ of the weights that is refreshed from θ only every C steps. Without it, every update changes the target it is chasing.

Two details that often go wrong: a time-limit cut (the episode is stopped, not finished) is not a terminal state, so d must stay 0 there and the target must still bootstrap; and the loss is usually Huber with gradient clipping, since targets can be large. The Huber loss (smooth L1) is squared for small errors and linear for large ones (|e| − 1/2 for |e| > 1), so one huge TD error cannot produce a huge gradient. The `train_dqn` function below uses both.

### Two refinements: prioritized replay and the dueling head

**Prioritized experience replay** ([Schaul et al. 2016](#references)). Uniform replay wastes updates on transitions the network already predicts well. Give transition i a priority p_i = |δ_i| + ε, where δ_i = y_i − Q(s_i, a_i) is its latest TD error, and sample it with probability

```text
P(i) = p_i^α / Σ_k p_k^α                     (α = 0 is uniform sampling, α = 1 fully proportional)
```

New transitions enter with the largest priority seen so far, so each is replayed at least once. Sampling more of the surprising transitions changes the distribution the loss is taken under, which biases the gradient; the fix is an **importance-sampling weight** on each loss term,

```text
w_i = ( N · P(i) )^(−β) / max_j w_j
```

with N the buffer size. At β = 1 the weight exactly undoes the prioritization in expectation (P(i) · w_i is the same for every i), at β = 0 there is no correction. Early training can tolerate the bias, the end cannot, so β is annealed from about 0.4 to 1. To sample in O(log N) rather than O(N), keep the priorities in a **sum-tree**: a binary tree whose leaves hold the p_i^α and whose inner nodes hold the sum of their children, so the root is the total. Draw a number u uniform in [0, total) and walk down: go left if u is below the left child's sum, otherwise subtract that sum and go right. Updating one priority changes the O(log N) sums on the path from its leaf to the root. Stratified sampling (split [0, total) into one segment per minibatch member, one draw in each) lowers the variance.

**Dueling networks** ([Wang et al. 2016](#references)). After a shared trunk, two heads: a state value V(s) and per-action advantages A(s, a), combined as

```text
Q(s, a) = V(s) + A(s, a) − (1/|A|) Σ_a' A(s, a')
```

Without the subtracted mean the split is not identifiable: V + c and A − c give the same Q for every constant c, so the network could put the value in either head. Subtracting the mean advantage pins it down (the mean of A over actions is exactly 0, so V(s) is the average of Q(s, ·) over actions, and A is each action's deviation from that average). The benefit: when several actions have almost the same value, as in states where the choice rarely matters, every update of a single action's Q also trains V(s), which all actions share.

## Build it

The code is in [`src/q_learning.py`](src/q_learning.py), [`src/dqn.py`](src/dqn.py) and [`src/cartpole.py`](src/cartpole.py).

### Step 1: Q-learning against SARSA on the cliff

The cliff is the one from [11.4](../04-monte-carlo-and-td/README.md): 4 × 12 grid, −1 per move, −100 and back to the start for the cliff. The only line that differs between the two functions is the target.

```python
import numpy as np
from q_learning import CliffWalking, q_learning, sarsa, greedy_path, render_path

env = CliffWalking()
for name, learn in [("Q-learning", q_learning), ("SARSA", sarsa)]:
    Q, totals = learn(env, episodes=500, alpha=0.5, eps=0.1, seed=0)
    path = greedy_path(env, Q)
    print(f"{name}: mean reward per episode over the last 100 training episodes = {totals[-100:].mean():.1f}")
    print("\n".join(render_path(env, path)))
    print("greedy path moves:", len(path) - 1, "\n")
```

```text
Q-learning: mean reward per episode over the last 100 training episodes = -30.1
............
............
************
SCCCCCCCCCCG
greedy path moves: 13 

SARSA: mean reward per episode over the last 100 training episodes = -22.2
...********.
****......*.
*.........**
SCCCCCCCCCCG
greedy path moves: 17 
```

Q-learning's greedy path is the optimal 13 moves along the cliff edge. SARSA's is 17 moves. But while learning, with ε = 0.1, Q-learning scores worse (−30.1 against −22.2 here), because its exploratory moves on the edge sometimes fall off.

One seed proves little. Averaging 20 seeds and changing ε:

```python
def mean_online_return(learn, eps, seeds=20):
    return np.mean([learn(env, 500, eps=eps, seed=s)[1][-100:].mean() for s in range(seeds)])

print(f"{'eps':>6}{'Q-learning':>12}{'SARSA':>9}")
for eps in [0.02, 0.05, 0.1, 0.2]:
    print(f"{eps:>6}{mean_online_return(q_learning, eps):>12.1f}{mean_online_return(sarsa, eps):>9.1f}")
```

```text
   eps  Q-learning    SARSA
  0.02       -18.9    -18.7
  0.05       -30.0    -21.2
   0.1       -49.0    -24.9
   0.2      -110.0    -43.1
```

The more the agent explores, the more the edge path costs while learning, and the more SARSA's safety pays. At ε = 0.02 the two nearly tie. The greedy policies tell the other half of the story: Q-learning's greedy path is the optimal one, while SARSA's is the longer, safer one, so judged without exploration Q-learning wins.

### Step 2: check against the exact answer

The cliff is deterministic, so value iteration on its model (built by querying the environment) gives q* exactly. Value iteration ([11.3](../03-dynamic-programming-for-rl/README.md)) repeatedly applies the Bellman optimality equation of [11.2](../02-markov-decision-processes/README.md) as an update, here q(s, a) ← r(s, a) + γ max_a′ q(s′, a′) (the goal counts as 0), starting from zero, until nothing changes. `optimal_q_by_value_iteration` does that.

```python
from q_learning import optimal_q_by_value_iteration

q_star = optimal_q_by_value_iteration(env)
Qq, _ = q_learning(env, 500, seed=0)
Qs, _ = sarsa(env, 500, seed=0)
print("best value at the start:  q* =", q_star[env.start].max(),
      "  Q-learning =", round(Qq[env.start].max(), 1), "  SARSA =", round(Qs[env.start].max(), 1))
```

```text
best value at the start:  q* = -13.0   Q-learning = -13.0   SARSA = -22.9
```

Q-learning's value at the start is the optimal −13 even though it behaves ε-greedily; SARSA's is about −23, close to the −22.2 it actually earned while exploring. They estimate different things, and each estimate is right for its own question.

### Step 3: a replay buffer

A ring buffer: preallocated arrays, one write position, and the oldest entries overwritten when full.

```python
import torch
from dqn import ReplayBuffer

buf = ReplayBuffer(capacity=5, obs_dim=2)
for i in range(7):                                    # 7 transitions into a buffer of 5
    buf.add(np.full(2, i), i % 2, float(i), np.full(2, i + 1), i == 6)
print("size:", len(buf), " stored first coordinates:", buf.s[:, 0], " next write position:", buf.pos)
s, a, r, s2, d = buf.sample(3)
print("batch shapes:", tuple(s.shape), tuple(a.shape), tuple(r.shape), tuple(s2.shape), tuple(d.shape))
```

```text
size: 5  stored first coordinates: [5. 6. 2. 3. 4.]  next write position: 2
batch shapes: (3, 2) (3,) (3,) (3, 2) (3,)
```

Transitions 0 and 1 were overwritten by 5 and 6.

### Step 4: the TD target, and why `done` matters

```python
from dqn import mlp, td_targets

torch.manual_seed(0)
net, target = mlp(4, 2, hidden=8), mlp(4, 2, hidden=8)
s2 = torch.randn(3, 4)
r = torch.tensor([1.0, 0.0, -1.0])
done = torch.tensor([0.0, 0.0, 1.0])
y = td_targets(target, r, s2, done, gamma=0.9)
by_hand = r + 0.9 * (1 - done) * target(s2).max(dim=1).values.detach()
print("targets:", y.numpy().round(3), " equal to by-hand:", torch.allclose(y, by_hand))
print("terminal transition target equals its reward:", float(y[2]) == -1.0)
```

```text
targets: [ 0.892 -0.259 -1.   ]  equal to by-hand: True
terminal transition target equals its reward: True
```

For the terminal transition, the whole bootstrap term is switched off, exactly like `target = r if done` in the tabular code. `td_targets` also has an `online_net` option for Double DQN ([van Hasselt et al. 2016](#references)): the online network picks the best next action and the target network evaluates it. A max over noisy estimates is biased upward, and this split reduces that overestimation. Exercise 3 shows the difference on numbers, and exercise 4 shows the same bias in a tabular problem.

### Step 5: DQN on a corridor where we know the answer

A corridor of six cells: start at cell 0, move left or right, reward 1 for reaching cell 5. Observations are one-hot vectors of the cell, so the network sees the state as a 6-number input rather than an index. With discount γ = 0.9 the exact answer is q*(s, right) = γ^(4−s) and q*(s, left) = γ × v*(max(s−1, 0)), so we can measure the error of the learned network.

```python
from q_learning import Corridor
from dqn import train_dqn

corridor = Corridor(n=6)
q_net, returns, ends = train_dqn(corridor, total_steps=3000, gamma=0.9, learning_starts=200,
                                 eps_duration=1500, target_update=200, hidden=32, seed=0)
with torch.no_grad():
    q_learned = q_net(torch.eye(6)[:5]).numpy()
q_exact = corridor.optimal_q(0.9)
print("learned q (left, right) for cells 0..4:\n", q_learned.round(2))
print("exact q*:\n", q_exact.round(2))
print("max abs error:", round(float(np.abs(q_learned - q_exact).max()), 3))
print("greedy action in every cell is 'right':", bool((q_learned.argmax(axis=1) == 1).all()))
```

```text
learned q (left, right) for cells 0..4:
 [[0.59 0.66]
 [0.59 0.73]
 [0.66 0.81]
 [0.72 0.9 ]
 [0.82 1.  ]]
exact q*:
 [[0.59 0.66]
 [0.59 0.73]
 [0.66 0.81]
 [0.73 0.9 ]
 [0.81 1.  ]]
max abs error: 0.011
greedy action in every cell is 'right': True
```

The network recovered all ten values closely from 3000 environment steps. Left from cell 0 hits the wall and wastes a step, so q*(0, left) = γ × v*(0).

### Step 6: CartPole

CartPole ([`src/cartpole.py`](src/cartpole.py), the classic task of [Barto, Sutton and Anderson 1983](#references), written out because `gymnasium` is not installed) has a 4-number state and two actions. Reward is 1 per step until the pole falls beyond 12 degrees or the cart leaves ±2.4, so the return is the number of steps survived (capped at 500).

```python
from cartpole import CartPole
from dqn import evaluate_policy

cart = CartPole(seed=0)
q_cart, returns, ends = train_dqn(cart, total_steps=8000, gamma=0.99, hidden=64, learning_starts=500,
                                  eps_duration=3000, target_update=250, train_every=2, seed=0)
print("episodes:", len(returns))
print("mean return, first 20 episodes:", round(float(np.mean(returns[:20])), 1))
print("mean return, last 10 episodes (still exploring a little):", round(float(np.mean(returns[-10:])), 1))
print("greedy evaluation over 5 fresh episodes:", evaluate_policy(CartPole(), q_cart, 5))
```

```text
episodes: 111
mean return, first 20 episodes: 18.8
mean return, last 10 episodes (still exploring a little): 200.8
greedy evaluation over 5 fresh episodes: [107.0, 114.0, 110.0, 105.0, 108.0]
```

Training returns rise from under 20 to about 200 within a few thousand steps, and the greedy policy survives over 100 steps in every test episode. This is a short run, and DQN on CartPole is known to be noisy: longer training and other seeds give a wide range of results, including collapses. Do not read much into one seed.

### Step 7: a sum-tree and prioritized sampling

`SumTree` and `PrioritizedReplay` live in [`src/dqn_extras.py`](src/dqn_extras.py). First the tree: put five priorities in, draw 50,000 samples, and compare the frequencies with the priorities; then change some priorities and check that the root still equals their sum.

```python
torch.set_num_threads(1)   # one thread keeps trained numbers identical across machines
from scipy.stats import chisquare
from dqn_extras import SumTree, PrioritizedReplay

pri = np.array([1.0, 2.0, 3.0, 4.0, 0.5])
tree = SumTree(5)
for i, p in enumerate(pri):
    tree.update(i, p)
rng = np.random.default_rng(0)
draws = np.array([tree.find(rng.random() * tree.total) for _ in range(50_000)])
counts = np.bincount(draws, minlength=5)
print("priorities      :", pri.tolist(), "| total", tree.total)
print("sampling shares :", (counts / counts.sum()).round(3).tolist())
print("priority shares :", (pri / pri.sum()).round(3).tolist(), "| chi-square p-value:", round(chisquare(counts, pri / pri.sum() * 50_000).pvalue, 3))
for i, p in [(0, 7.0), (3, 0.0), (2, 1.5)]:
    pri[i] = p
    tree.update(i, p)
print("after three updates, root", tree.total, "equals sum", pri.sum())

buf = PrioritizedReplay(capacity=16, obs_dim=1, alpha=1.0, seed=0)
for i in range(10):
    buf.add(np.array([float(i)]), 0, 0.0, np.array([0.0]), False)
buf.update_priorities(np.arange(10), np.arange(1, 11) - buf.eps)      # transition i gets priority i + 1
for beta in (0.0, 0.4, 1.0):
    _, idx, w = buf.sample(6, beta=beta)
    p = (idx + 1) / 55.0
    print(f"beta {beta}: sampled {idx.tolist()}, weights {[round(float(v), 2) for v in w]}, P(i) * w_i = {[round(float(v), 4) for v in p * w.numpy()]}")
```

Expected output:

```text
priorities      : [1.0, 2.0, 3.0, 4.0, 0.5] | total 10.5
sampling shares : [0.097, 0.185, 0.287, 0.382, 0.048]
priority shares : [0.095, 0.19, 0.286, 0.381, 0.048] | chi-square p-value: 0.062
after three updates, root 11.0 equals sum 11.0
beta 0.0: sampled [2, 4, 5, 6, 8, 9], weights [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], P(i) * w_i = [0.0545, 0.0909, 0.1091, 0.1273, 0.1636, 0.1818]
beta 0.4: sampled [2, 5, 6, 8, 8, 9], weights [1.0, 0.76, 0.71, 0.64, 0.64, 0.62], P(i) * w_i = [0.0545, 0.0827, 0.0907, 0.1054, 0.1054, 0.1123]
beta 1.0: sampled [3, 3, 6, 7, 8, 9], weights [1.0, 1.0, 0.57, 0.5, 0.44, 0.4], P(i) * w_i = [0.0727, 0.0727, 0.0727, 0.0727, 0.0727, 0.0727]
```

The sampling shares match the priority shares (chi-square p-value 0.06, no evidence of a difference), and after three updates, one of which sets a priority to 0 (that transition can no longer be drawn), the root still equals the sum of the leaves. The last three lines are the importance-sampling correction: at β = 0 the weights are all 1 and the product P(i) · w_i is just the sampling probability, which grows with the index because the priorities do; at β = 1 the product P(i) · w_i is the same for every sampled transition (0.0727), so the expected update is back to the uniform one. At β = 0.4 the correction is partial. Weights are scaled so the largest is 1, and a transition that is likely to be drawn gets the smaller weight.

### Step 8: the four variants

Plain Double DQN (the `train_dqn` of Step 5), prioritized replay, a dueling head and both together, on the two environments. The corridor now has 20 cells and a reward only at the far end, and we report the mean absolute error of the learned q against the exact q* after 3,000 steps (six seeds). On CartPole we report the greedy return over five evaluation episodes after 8,000 steps (five seeds).

```python
from dqn import mlp
from dqn_extras import train_dqn_plus, DuelingQNet
from q_learning import Corridor
from cartpole import CartPole
from dqn import evaluate_policy

variants = [("plain", {}), ("prioritized", dict(prioritized=True)), ("dueling", dict(dueling=True)),
            ("both", dict(prioritized=True, dueling=True))]
exact = Corridor(n=20).optimal_q(0.95)
print(f"{'variant':>12} {'corridor error (6 seeds)':>40} {'mean':>6} {'CartPole return (5 seeds)':>34} {'mean':>6}")
for name, kw in variants:
    errs, rets = [], []
    for seed in range(6):
        q, _, _ = train_dqn_plus(Corridor(n=20, max_steps=100), 3000, gamma=0.95, learning_starts=200, eps_duration=2000,
                                 target_update=200, hidden=32, seed=seed, **kw)
        with torch.no_grad():
            errs.append(float(np.abs(q(torch.eye(20)[:19]).numpy() - exact).mean()))
    for seed in range(5):
        q, _, _ = train_dqn_plus(CartPole(seed=seed), 8000, gamma=0.99, hidden=64, learning_starts=500, eps_duration=3000,
                                 target_update=250, train_every=2, seed=seed, **kw)
        rets.append(float(np.mean(evaluate_policy(CartPole(), q, 5))))
    print(f"{name:>12} {str(np.round(errs, 2).tolist()):>40} {np.mean(errs):>6.3f} {str(np.round(rets).astype(int).tolist()):>34} {np.mean(rets):>6.1f}")
```

Expected output:

```text
     variant                 corridor error (6 seeds)   mean          CartPole return (5 seeds)   mean
       plain      [0.15, 0.34, 0.4, 0.22, 0.68, 0.24]  0.337          [109, 181, 119, 142, 101]  130.4
 prioritized     [0.16, 0.23, 0.22, 0.18, 0.66, 0.18]  0.272           [96, 100, 250, 144, 115]  140.7
     dueling     [0.21, 0.19, 0.54, 0.24, 0.23, 0.57]  0.331           [91, 115, 253, 198, 203]  171.8
        both      [0.18, 0.22, 0.2, 0.57, 0.21, 0.26]  0.274           [151, 112, 113, 94, 115]  117.0
```

None of the three additions is clearly better than plain Double DQN here, and we should say so. On the corridor, prioritized replay lowers the mean error from 0.337 to 0.272, but the seed-to-seed spread of one variant is 0.15 to 0.68, much larger than the gap between variants; dueling alone and the combination show the same noise (0.331 and 0.274). On CartPole the dueling head has the highest mean (171.8 against 130.4) and the combination the lowest (117.0), but individual runs range from 91 to 253 within each row, and five seeds cannot separate them. The published gains of these methods come from Atari, with millions of frames and many tasks, where they were measured in aggregate; a small environment with a short run is not where a dueling head or a prioritized buffer pays off, and the extra machinery (a sum-tree, β annealing, one more hyperparameter α) has a cost. As a practical rule, add them one at a time to a working baseline and compare over many seeds.

## Use it

The tabular code needs no library. For the network, the check that the hand-written pieces are what a framework would compute is the gradient: with the target held constant, the loss sends gradient only into the online network and only through the Q-value of the action taken. We verify both with PyTorch's autograd.

```python
torch.manual_seed(1)
online, target = mlp(4, 3, hidden=8), mlp(4, 3, hidden=8)
s, s2 = torch.randn(5, 4), torch.randn(5, 4)
a = torch.tensor([0, 1, 2, 1, 0])
r, done = torch.randn(5), torch.zeros(5)

y = td_targets(target, r, s2, done, gamma=0.99)
out = online(s)
out.retain_grad()
loss = ((out.gather(1, a.unsqueeze(1)).squeeze(1) - y) ** 2).mean()
loss.backward()
print("target network received gradients:", any(p.grad is not None for p in target.parameters()))
print("online network received gradients:", all(p.grad is not None for p in online.parameters()))
mask = torch.zeros_like(out).scatter_(1, a.unsqueeze(1), 1.0)
print("output gradient is zero off the chosen action:", bool((out.grad * (1 - mask) == 0).all()))
```

```text
target network received gradients: False
online network received gradients: True
output gradient is zero off the chosen action: True
```

## Common mistakes

- **Treating a time limit as a terminal state.** If the episode ends because of a step cap, the state still has future value. Store `terminated` (not `terminated or truncated`) as `done`; the code above does.
- **Letting gradients flow through the target.** The target uses the network, so forgetting `torch.no_grad()` silently turns the update into a different, unstable algorithm.
- **Judging Q-learning by its online return.** With ε-greedy behaviour it can score worse than SARSA while learning the better greedy policy. Evaluate the greedy policy separately.
- **Training before the buffer has data.** A minibatch sampled from a handful of transitions repeats them and overfits; wait for `learning_starts` transitions.
- **Reading one DQN run as a result.** Deep RL results vary a lot across seeds. Report several seeds before claiming one variant beats another.

## Summary

- Q-learning: Q(S, A) += α [R + γ max_a′ Q(S′, a′) − Q(S, A)]. It is off-policy: it learns q* while following any exploring behaviour policy.
- On the cliff, Q-learning finds the optimal edge path (13 moves) but falls off while exploring; SARSA learns the safer 17-move path and earns more during learning.
- DQN replaces the table by a network trained on targets y = r + γ (1 − d) max_a′ Q_θ⁻(s′, a′), with no gradient through y.
- Replay breaks the correlation between consecutive samples; the target network keeps the regression target from moving at every step.
- Double DQN picks the action with the online network and evaluates it with the target network to reduce overestimation from the max.
- A time-limit cut is not a terminal state.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Watkins, C. J. C. H. (1989). *Learning from delayed rewards*. PhD thesis, King's College, Cambridge.
- Watkins, C. J. C. H., Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279–292. https://doi.org/10.1007/BF00992698
- Lin, L.-J. (1992). Self-improving reactive agents based on reinforcement learning, planning and teaching. *Machine Learning*, 8, 293–321. https://doi.org/10.1007/BF00992699
- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. https://doi.org/10.1038/nature14236
- van Hasselt, H., Guez, A., Silver, D. (2016). Deep reinforcement learning with double Q-learning. *Proceedings of AAAI 2016*. https://arxiv.org/abs/1509.06461
- van Hasselt, H. (2010). Double Q-learning. *Advances in Neural Information Processing Systems 23*.
- Barto, A. G., Sutton, R. S., Anderson, C. W. (1983). Neuronlike adaptive elements that can solve difficult learning control problems. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-13(5), 834–846. https://doi.org/10.1109/TSMC.1983.6313077
- Sutton, R. S., Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press. Sections 6.4-6.7 (Examples 6.6 and 6.7) and 11.3. http://incompleteideas.net/book/the-book-2nd.html
- Schaul, T., Quan, J., Antonoglou, I., Silver, D. (2016). Prioritized experience replay. *ICLR 2016*. https://arxiv.org/abs/1511.05952
- Wang, Z., Schaul, T., Hessel, M., van Hasselt, H., Lanctot, M., de Freitas, N. (2016). Dueling network architectures for deep reinforcement learning. *ICML 2016*. https://arxiv.org/abs/1511.06581
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 19, "Reinforcement Learning".
