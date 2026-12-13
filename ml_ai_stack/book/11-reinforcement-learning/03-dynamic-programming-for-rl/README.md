# 11.3 Dynamic programming: value and policy iteration

> Track: **Core** · Time: ~75 min · Prerequisites: [11.2 Markov decision processes](../02-markov-decision-processes/README.md)
>
> You will be able to: implement iterative policy evaluation, policy iteration and value iteration, prove why they converge, and check that both reach the same optimal values on a slippery FrozenLake-style grid and as the solution of a linear program.

**Origin.** Value iteration goes back to Bellman's *Dynamic Programming* ([Bellman 1957](#references)); policy iteration was introduced by Ronald Howard ([Howard 1960](#references)). Linear-programming formulations of MDPs followed soon after (Manne 1960; d'Epenoux 1963).

## Why this matters

When you know the rules of the environment (the transition probabilities p and rewards r), you do not need to learn by trial and error: you can compute the optimal policy. That is planning, and it is the reference point for everything that follows. Most value-based learning methods in this part (Monte Carlo, TD, Q-learning, DQN) approximate the evaluation and improvement steps of this chapter from samples instead of the full model (generalized policy iteration). Inventory control, maintenance scheduling and queueing problems with a few thousand states are still solved exactly this way. Being able to compute the true optimum on a small problem is also how you test a learning agent.

## Intuition

In [11.2](../02-markov-decision-processes/README.md) we solved for the value of a fixed policy with one linear solve. Two new ideas turn that into a way to find the best policy.

**Improve by being greedy.** Once you know v_π, look one step ahead: in each state, pick the action that leads to the best expected reward-plus-value. The resulting policy is never worse, and it is strictly better somewhere unless π was already optimal. In 11.2 one such step turned the random walker into the shortest-path policy.

**Iterate instead of solving.** The Bellman equation v = r_π + γP_π v says v is a fixed point. Start with any guess, for example all zeros, and repeatedly replace v by the right-hand side. Each sweep makes the guess more accurate. In the 4 × 4 grid, after one sweep every non-exit cell has value −1 (one step paid, nothing known beyond). After two sweeps the cells next to an exit are −1.75 and the rest −2. Information about the exits spreads outward one cell per sweep.

Policy iteration alternates the two ideas to completion. Value iteration merges them: it takes the max over actions inside every sweep. Both are instances of **generalized policy iteration**:

```mermaid
flowchart LR
    V["value estimate v"] -- "greedy improvement: pi = greedy(v)" --> PI["policy pi"]
    PI -- "evaluation: v toward v_pi" --> V
```

The two processes pull against each other (a new policy makes the old values wrong, new values make the old policy non-greedy) and settle only at v* and π*.

## The idea, precisely

### Iterative policy evaluation

The Bellman expectation operator for policy π maps a value vector v to

```text
(T_π v)(s) = Σ_a π(a|s) [ r(s, a) + γ Σ_{s′} p(s′|s, a) v(s′) ]       or      T_π v = r_π + γ P_π v
```

v_π is its fixed point. Iterative policy evaluation computes v_{k+1} = T_π v_k. For γ < 1, T_π is a **γ-contraction** in the max norm ‖x‖_∞ = max_s |x(s)|: for any u, w,

```text
‖T_π u − T_π w‖_∞ = γ ‖P_π (u − w)‖_∞ ≤ γ ‖u − w‖_∞
```

because each row of P_π averages the entries of u − w, and an average is never larger than the largest entry. Applying this with w = v_π gives ‖v_k − v_π‖_∞ ≤ γ^k ‖v_0 − v_π‖_∞: the error shrinks by at least a factor γ per sweep. (For γ = 1 in an episodic task the same holds over enough steps, provided the policy always reaches a terminal state.)

### Policy improvement

Given v_π, the greedy policy is π′(s) = argmax_a q_π(s, a), where q_π(s, a) = r(s, a) + γ Σ p(s′|s, a) v_π(s′).

**Policy improvement theorem.** If q_π(s, π′(s)) ≥ v_π(s) in every state, then v_π′(s) ≥ v_π(s) in every state.

Proof sketch: start from v_π(s) ≤ q_π(s, π′(s)) = E[R_{t+1} + γ v_π(S_{t+1}) | S_t = s, A_t = π′(s)]. Apply the same inequality to v_π(S_{t+1}) inside, then to v_π(S_{t+2}), and so on. Each time one more step is taken by π′, and in the limit the right side is the expected return of following π′ forever, which is v_π′(s).

The greedy policy satisfies the condition, because q_π(s, π′(s)) = max_a q_π(s, a) ≥ Σ_a π(a|s) q_π(s, a) = v_π(s). If the greedy policy is no better anywhere, then v_π(s) = max_a q_π(s, a) for all s, which is the Bellman optimality equation: π is optimal.

### Policy iteration

```text
start with any policy π
repeat:
    evaluate:  v ← v_π                      (linear solve or iterative evaluation)
    improve:   π′(s) ← argmax_a q(s, a)     (keep the old action if it ties for best)
until π′ = π
```

Each round gives a policy at least as good, and strictly better somewhere unless it is optimal. A finite MDP has finitely many deterministic policies (|A|^|S|), so policy iteration stops after finitely many rounds; in practice it needs very few, often fewer than ten. Keeping the old action on ties prevents it from flipping forever between equally good actions.

### Value iteration

Instead of evaluating each policy fully, do one sweep of the **Bellman optimality operator**

```text
(T* v)(s) = max_a [ r(s, a) + γ Σ_{s′} p(s′|s, a) v(s′) ]
```

and repeat: v_{k+1} = T* v_k. T* is also a γ-contraction (the max of several contractions, because |max_a x_a − max_a y_a| ≤ max_a |x_a − y_a|), so v_k converges to its unique fixed point, v*, from any start, with error at most γ^k ‖v_0 − v*‖_∞. When the change between sweeps is small, the distance to v* is small too:

```text
‖v_{k+1} − v*‖_∞ ≤ γ / (1 − γ) · ‖v_{k+1} − v_k‖_∞
```

(from the triangle inequality and the contraction property). So stopping when the change is below θ guarantees an error below γθ/(1 − γ). Finally, read off the policy greedily from v.

### Cost

One sweep of either operator touches every (s, a, s′) triple: O(|S|²|A|) work with dense arrays, less when transitions are sparse. Policy iteration does fewer, more expensive rounds (each includes a full evaluation); value iteration does many cheap sweeps. Both need the full model p, and both enumerate all states, which is impossible for chess or images. That limitation is what the learning methods of the next chapters remove.

## Build it

The code lives in [`src/dp_rl.py`](src/dp_rl.py); the core loops are shown here. We reuse the 4 × 4 grid from [11.2](../02-markov-decision-processes/README.md) (exits in two corners, −1 per move, γ = 1) and, later, a slippery FrozenLake-style grid.

### Step 1: iterative policy evaluation

```python
import numpy as np
from dp_rl import gridworld, frozen_lake, policy_arrows, FROZEN_LAKE_4X4

grid = gridworld()                            # FiniteMDP with P (16, 4, 16), R (16, 4)
random_pi = np.full((16, 4), 0.25)


def evaluate(mdp, pi, theta=1e-10):
    P_pi = np.einsum("sa,sat->st", pi, mdp.P)
    r_pi = (pi * mdp.R).sum(axis=1)
    v, sweeps = np.zeros(mdp.n_states), 0
    while True:
        new = r_pi + mdp.gamma * P_pi @ v
        sweeps += 1
        if np.abs(new - v).max() < theta:
            return new, sweeps
        v = new


v, sweeps = evaluate(grid, random_pi)
print(f"{sweeps} sweeps; max error vs exact solve: {np.abs(v - grid.evaluate_exact(random_pi)).max():.1e}")
print(v.reshape(4, 4).round(1))
```

```text
426 sweeps; max error vs exact solve: 1.7e-09
[[  0. -14. -20. -22.]
 [-14. -18. -20. -20.]
 [-20. -20. -18. -14.]
 [-22. -20. -14.   0.]]
```

The iteration reaches the exact values from 11.2. Note the error (1.7e-09) is larger than θ = 1e-10: a small change between sweeps does not mean a small error when γ = 1, because the bound γθ/(1 − γ) is infinite. It also takes many sweeps: the random walker needs up to 22 steps on average to exit, so information about the exits needs many sweeps to settle.

### Step 2: the greedy policy settles long before the values do

Stop evaluation after k sweeps, act greedily on the partial values, and evaluate that greedy policy exactly (G marks an exit, arrows are rows of the grid):

```python
P_pi = np.einsum("sa,sat->st", random_pi, grid.P)
r_pi = (random_pi * grid.R).sum(axis=1)
grid_desc = ["GFFF", "FFFF", "FFFF", "FFFG"]
v = np.zeros(16)
for k in range(1, 6):
    v = r_pi + P_pi @ v
    pi_k = np.zeros((16, 4))
    pi_k[np.arange(16), grid.q_from_v(v).argmax(axis=1)] = 1
    try:
        worst = f"worst cell {grid.evaluate_exact(pi_k).min():.0f}"
    except np.linalg.LinAlgError:
        worst = "some cells never reach an exit"
    print(f"k={k}: v(3) = {v[3]:6.2f}   greedy: {' '.join(policy_arrows(pi_k, grid_desc))}   {worst}")
```

```text
k=1: v(3) =  -1.00   greedy: G<^^ ^^^^ ^^^v ^^>G   some cells never reach an exit
k=2: v(3) =  -2.00   greedy: G<<^ ^^^v ^^>v ^>>G   some cells never reach an exit
k=3: v(3) =  -3.00   greedy: G<<v ^^vv ^^>v ^>>G   worst cell -3
k=4: v(3) =  -3.97   greedy: G<<v ^^vv ^^>v ^>>G   worst cell -3
k=5: v(3) =  -4.91   greedy: G<<v ^^vv ^^>v ^>>G   worst cell -3
```

After 3 sweeps the values are still far from v_π (v(3) = −3 against the true −22), yet the greedy policy is already optimal: every cell reaches an exit in at most 3 moves. Early on, many actions tie and `argmax` picks "up", which bumps into the top wall forever. Two lessons: you rarely need exact values to improve a policy, and ties need care.

### Step 3: policy iteration

Evaluate, improve greedily, repeat until the policy stops changing. On ties keep the old action, so the loop cannot cycle between equally good policies.

```python
def greedy(mdp, v, old_pi=None):
    q = mdp.q_from_v(v)
    best = q.argmax(axis=1)
    if old_pi is not None:                                  # keep the old action if it ties
        old = old_pi.argmax(axis=1)
        keep = q[np.arange(mdp.n_states), old] >= q.max(axis=1) - 1e-9
        best = np.where(keep, old, best)
    pi = np.zeros_like(mdp.R)
    pi[np.arange(mdp.n_states), best] = 1.0
    return pi


def policy_iteration(mdp):
    pi = np.full_like(mdp.R, 1.0 / mdp.n_actions)
    rounds = 0
    while True:
        v, _ = evaluate(mdp, pi)
        rounds += 1
        new_pi = greedy(mdp, v, old_pi=pi if rounds > 1 else None)
        if rounds > 1 and np.array_equal(new_pi, pi):
            return pi, v, rounds
        pi = new_pi


pi_star, v_star, rounds = policy_iteration(grid)
print(f"stable after {rounds} evaluations")
print(v_star.reshape(4, 4).round(6))
```

```text
stable after 2 evaluations
[[ 0. -1. -2. -3.]
 [-1. -2. -3. -2.]
 [-2. -3. -2. -1.]
 [-3. -2. -1.  0.]]
```

The first evaluation is of the random policy; its greedy policy is already optimal, and the second evaluation confirms that nothing changes.

### Step 4: value iteration

One line per sweep: back up the best action's value everywhere.

```python
def value_iteration(mdp, theta=1e-10):
    v, sweeps = np.zeros(mdp.n_states), 0
    while True:
        new = mdp.q_from_v(v).max(axis=1)
        sweeps += 1
        if np.abs(new - v).max() < theta:
            return new, greedy(mdp, new), sweeps
        v = new


v_vi, pi_vi, sweeps = value_iteration(grid)
print(f"{sweeps} sweeps; same values as policy iteration: {np.allclose(v_vi, v_star)}")
```

```text
4 sweeps; same values as policy iteration: True
```

On this grid the optimal values are exact after 3 sweeps (the longest shortest path is 3 moves), and the 4th sweep confirms that nothing changes.

### Step 5: a slippery FrozenLake

Now a harder problem, modelled on the FrozenLake environment from Gymnasium. The agent starts at S and gets reward 1 for reaching the goal G; falling into a hole H ends the episode with 0. The ice is slippery: the agent moves in the intended direction with probability 1/3 and slides to each side (perpendicular to the intended direction) with probability 1/3. We use γ = 0.99.

```text
S F F F
F H F H
F F F H
H F F G
```

```python
lake = frozen_lake()                                       # slippery, gamma = 0.99
pi_pi, v_pi, rounds = policy_iteration(lake)
v_vi, pi_vi, sweeps = value_iteration(lake)

print(f"policy iteration: {rounds} evaluations; value iteration: {sweeps} sweeps")
print(f"max |v_PI - v_VI| = {np.abs(v_pi - v_vi).max():.1e}; same policy: {np.array_equal(pi_pi, pi_vi)}")
print("v*:")
print(v_vi.reshape(4, 4).round(3))
print("policy:", " ".join(policy_arrows(pi_vi, FROZEN_LAKE_4X4)))
```

```text
policy iteration: 3 evaluations; value iteration: 571 sweeps
max |v_PI - v_VI| = 1.3e-11; same policy: True
v*:
[[0.542 0.499 0.471 0.457]
 [0.558 0.    0.358 0.   ]
 [0.592 0.643 0.615 0.   ]
 [0.    0.742 0.863 0.   ]]
policy: <^^^ <H>H ^v<H H>vG
```

The two algorithms agree to 1e-11 and choose the same actions. The policy looks strange until you remember the slipping: from the start it pushes *left*, into the wall. Pushing left can only slide it up (into the wall, staying put) or down (toward the goal), never right along the dangerous top row. In the cell just left of the first hole (second row) it pushes left too, so it can never slip right into that hole. Being careful beats being fast. (In the second row, third column, between the two holes, left and right are exactly tied, since each slips into a hole with probability 1/3; `argmax` picks the first of the tied actions in the order up, right, down, left, which gives `>`.)

Two more checks. The optimal values must satisfy the Bellman optimality equation, and without slipping the problem becomes a shortest path: 6 moves to the goal, with the reward discounted 5 times.

```python
from dp_rl import bellman_optimality_residual

print(f"Bellman optimality residual: {bellman_optimality_residual(lake, v_vi):.1e}")
v_ice, _, _ = value_iteration(frozen_lake(slippery=False))
print(f"no slipping: v*(start) = {v_ice[0]:.6f}, 0.99**5 = {0.99 ** 5:.6f}")

# With gamma = 1, the value of a policy is its probability of reaching the goal.
p_goal = frozen_lake(gamma=1.0).evaluate_exact(pi_vi)[0]
print(f"probability that the optimal policy reaches the goal: {p_goal:.6f} (14/17 = {14 / 17:.6f})")
```

```text
Bellman optimality residual: 9.5e-11
no slipping: v*(start) = 0.950990, 0.99**5 = 0.950990
probability that the optimal policy reaches the goal: 0.823529 (14/17 = 0.823529)
```

The careful policy reaches the goal 82% of the time. Some risk cannot be avoided on this map: even with γ = 1, where speed does not matter at all, the best possible success probability is the same 14/17 (exercise 4).

### Step 6: how fast does value iteration converge?

The contraction argument guarantees ‖v_k − v*‖_∞ ≤ γ^k ‖v_0 − v*‖_∞. Compare the guarantee with reality:

```python
v = np.zeros(16)
start_err = np.abs(v - v_vi).max()
for k in range(1, 301):
    v = lake.q_from_v(v).max(axis=1)
    if k in (10, 50, 100, 200, 300):
        print(f"k={k:3d}: error {np.abs(v - v_vi).max():.1e}   bound gamma^k * error_0 = {0.99 ** k * start_err:.1e}")
```

```text
k= 10: error 5.0e-01   bound gamma^k * error_0 = 7.8e-01
k= 50: error 1.6e-01   bound gamma^k * error_0 = 5.2e-01
k=100: error 3.3e-02   bound gamma^k * error_0 = 3.2e-01
k=200: error 1.0e-03   bound gamma^k * error_0 = 1.2e-01
k=300: error 3.3e-05   bound gamma^k * error_0 = 4.2e-02
```

The bound holds, but here the error falls much faster than γ^k, because holes end most trajectories well before discounting matters. On problems where rewards are far away and γ is close to 1, value iteration really can need on the order of 1 / (1 − γ) sweeps per factor e of accuracy (about 100 here), which is why policy iteration, with its handful of rounds, often wins when the linear solves are affordable.

## Use it

A third, independent way to find v*: it is the smallest vector that satisfies v(s) ≥ r(s, a) + γ Σ p(s′|s, a) v(s′) for every state and action. That is a linear program, and SciPy's HiGHS solver handles it directly:

```text
minimize   Σ_s v(s)
subject to γ Σ_{s′} p(s′|s, a) v(s′) − v(s) ≤ −r(s, a)    for all s, a
```

Why the smallest? Any feasible v satisfies v ≥ T* v, and applying the monotone operator T* repeatedly gives v ≥ T*^k v → v*. So every feasible point is ≥ v* in every state, and v* itself is feasible, so it minimizes the sum.

```python
from scipy.optimize import linprog

S, A = lake.n_states, lake.n_actions
A_ub = (lake.gamma * lake.P - np.eye(S)[:, None, :]).reshape(S * A, S)
b_ub = -lake.R.reshape(-1)
res = linprog(c=np.ones(S), A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * S, method="highs")
print(res.message)
print(f"max |v_LP - v_VI| = {np.abs(res.x - v_vi).max():.1e}")
```

```text
Optimization terminated successfully. (HiGHS Status 7: Optimal)
max |v_LP - v_VI| = 2.8e-09
```

Three algorithms, one answer. The LP view matters beyond small MDPs: the dual variables of this LP are, up to normalisation, the discounted state-action occupancy measure d(s, a), the expected discounted number of visits to each pair under a policy, which is a way to describe a policy by where it spends its time.

## Common mistakes

- **Stopping on a small change and assuming a small error.** With γ close to 1 the error can be up to γθ/(1 − γ), a hundred times θ for γ = 0.99, and with γ = 1 there is no such bound at all (Step 1).
- **Breaking ties with plain `argmax` inside policy iteration.** Two equally good actions can make the policy flip back and forth forever. Keep the old action unless a new one is strictly better.
- **Greedy policies that never terminate.** With γ = 1 a greedy policy built from poor values can loop forever (Step 2), and its evaluation then has no solution. Start from a policy that terminates, or use γ < 1.
- **Updating values in place without realizing it.** Writing `v[s] = ...` inside a loop over states uses some new values in the same sweep (Gauss-Seidel). That is valid and often faster, but it is a different algorithm from the synchronous update; do not mix the two when comparing sweep counts.
- **Forgetting that DP needs the model.** Value and policy iteration need p(s′|s, a) for every state and action. If you can only sample the environment, you need the methods of [11.4](../04-monte-carlo-and-td/README.md) onward.

## Summary

- Iterative policy evaluation applies T_π v = r_π + γ P_π v repeatedly; T_π is a γ-contraction, so the error shrinks by γ per sweep.
- Policy improvement theorem: acting greedily with respect to v_π gives a policy at least as good everywhere; if it is no better, π is optimal.
- Policy iteration alternates full evaluation and greedy improvement and stops after a few rounds; value iteration applies v ← max_a [r + γ P v] until it converges.
- Both reach the same v* (checked here on a slippery FrozenLake, and against an LP solver); stopping when changes are below θ guarantees an error below γθ/(1 − γ).
- DP needs the full model and a sweep over all states. Learning methods replace the full sums with samples.

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Sutton, R. S., Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press. Chapter 4, "Dynamic Programming" (Example 4.1 and Figure 4.1). http://incompleteideas.net/book/the-book-2nd.html
- Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.
- Howard, R. A. (1960). *Dynamic Programming and Markov Processes*. MIT Press.
- Manne, A. S. (1960). Linear programming and sequential decisions. *Management Science*, 6(3), 259–267. https://doi.org/10.1287/mnsc.6.3.259
- d'Epenoux, F. (1963). A probabilistic production and inventory problem. *Management Science*, 10(1), 98–108. https://doi.org/10.1287/mnsc.10.1.98
- Puterman, M. L. (1994). *Markov Decision Processes: Discrete Stochastic Dynamic Programming*. Wiley. Chapter 6. https://doi.org/10.1002/9780470316887
- Farama Foundation. Gymnasium, FrozenLake environment. https://gymnasium.farama.org/environments/toy_text/frozen_lake/
