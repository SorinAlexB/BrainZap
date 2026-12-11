# 11.8 Model-based RL

> Track: **Deep** · Time: ~80 min · Prerequisites: [11.3 Dynamic programming](../03-dynamic-programming-for-rl/README.md), [11.5 Q-learning and DQN](../05-q-learning-and-dqn/README.md), [4.4 Monte Carlo tree search](../../04-roots-of-ai/04-monte-carlo-tree-search/README.md)
>
> You will be able to: fit a tabular model from experience and plan with it, bound the value error that a model error causes, implement Dyna-Q and Dyna-Q+ and measure what planning buys, and show with a neural dynamics model why errors compound over long rollouts.

**Origin.** Sutton ([1990](#references)) proposed Dyna, an architecture that learns a model from real experience and uses it to generate extra simulated updates for a value-based learner. Moore and Atkeson ([1993](#references)) made the planning updates more efficient with prioritized sweeping. Dyna-Q and Dyna-Q+ as presented here follow Chapter 8 of Sutton and Barto ([2018](#references)).

## Why this matters

Real interaction is expensive: a robot wears out, a user gets annoyed, a simulator costs money. Model-free methods ([11.4](../04-monte-carlo-and-td/README.md) to [11.6](../06-policy-gradients/README.md)) use every transition once and forget it. A **model** is a learned guess about how the world responds to actions. With one, each real transition can be replayed in imagination many times, and decisions can be chosen by looking ahead. The price is a new kind of error: the agent can learn to exploit mistakes of its own model. Modern systems that plan with learned models (MuZero, Dreamer and others, see the end of the chapter) and the planning inside AlphaZero-style search build on the ideas in this chapter.

## Intuition

A model answers two questions about the environment: from state s with action a, which state s' comes next, and which reward r? There are two ways to use it.

- **Background planning** (Dyna). Between real steps, pick state-action pairs the agent has already seen, ask the model what happens and apply the ordinary Q-learning update to that imagined transition. The value function improves while the agent "thinks".
- **Decision-time planning.** When it is time to act, search forward from the current state with the model, choose the best first action and throw the search away. Monte Carlo tree search ([4.4](../../04-roots-of-ai/04-monte-carlo-tree-search/README.md)) does this with a tree and UCB1; **random shooting**, used below, samples whole action sequences and keeps the best one.

```mermaid
flowchart LR
    E[real environment] -- real transitions --> Q[value function / policy]
    E -- real transitions --> M[model]
    M -- simulated transitions --> Q
    Q -- acts --> E
```

Three questions decide whether this pays off. Is the model accurate where the planner goes? Does a small model error stay small as it is chained over many steps? Is the real step cheaper to replace than the extra computation costs? A wrong model fails silently: the value function is updated toward a world that does not exist.

## The idea, precisely

### A tabular model from counts

For a finite MDP, collect transitions (s, a, r, s'). With N(s, a) the number of times a was tried in s and N(s, a, s') the number of times it led to s', the maximum-likelihood model is

```text
P̂(s' | s, a) = N(s, a, s') / N(s, a)          R̂(s, a) = (sum of rewards observed after (s, a)) / N(s, a)
```

Each row P̂(· | s, a) is a vector of empirical frequencies, so its entries have standard deviation of order 1/√N(s, a): the L1 error of a row shrinks like 1/√N, and quadrupling the data halves it. A pair never tried has no estimate; in the code it becomes a self-loop with a chosen reward.

### How model error turns into value error

Fix a policy π and let P_π, r_π be its transition matrix and reward vector in the true MDP, P̂_π, r̂_π in the model. Then V = r_π + γ P_π V and V̂ = r̂_π + γ P̂_π V̂ (true and model values). Subtract, adding and subtracting γ P̂_π V:

```text
V̂ − V = (r̂_π − r_π) + γ P̂_π (V̂ − V) + γ (P̂_π − P_π) V
⇒ V̂ − V = (I − γ P̂_π)⁻¹ [ (r̂_π − r_π) + γ (P̂_π − P_π) V ]
```

The matrix (I − γ P̂_π)⁻¹ = Σ_k γ^k P̂_π^k has every row summing to 1/(1 − γ) and non-negative entries, so its max-row-sum norm is 1/(1 − γ). With ε_r = max |R̂ − R| and ε_P = max over (s, a) of ‖P̂(· | s, a) − P(· | s, a)‖₁:

```text
‖V̂ − V‖_∞ ≤ ( ε_r + γ ε_P ‖V‖_∞ ) / (1 − γ)
```

The bound is loose, but its shape is informative: a model error is amplified by the effective horizon 1/(1 − γ) and, through ‖V‖_∞, by it a second time. Planning for a long horizon with a slightly wrong model magnifies the error. We check the bound numerically below.

### Planning with the learned model

Given (P̂, R̂), solve the model as an MDP: value iteration ([11.3](../03-dynamic-programming-for-rl/README.md)) on the arrays gives Q̂*, and the greedy policy of Q̂* is evaluated in the real MDP. When the data are sufficient this policy is close to optimal, and it was obtained with no further interaction.

### Dyna-Q

Dyna-Q keeps a Q-table and a **deterministic** model: a dictionary from (s, a) to the last observed (r, s', done). One real step of Dyna-Q:

```text
choose A in S epsilon-greedily from Q;  take A, observe R, S'
Q(S, A) ← Q(S, A) + α [ R + γ max_a Q(S', a) − Q(S, A) ]          (direct RL; no bootstrap if S' is terminal)
Model(S, A) ← (R, S', done)                                      (model learning)
repeat n times:                                                  (planning)
    pick a previously experienced pair (s, a) at random
    (r, s', done) ← Model(s, a)
    Q(s, a) ← Q(s, a) + α [ r + γ max_a' Q(s', a') − Q(s, a) ]
```

With n = 0 it is exactly Q-learning ([11.5](../05-q-learning-and-dqn/README.md)); we test that. Planning is the same update applied to simulated rather than real transitions, so the cost is computation, not interaction. A deterministic last-seen model is right only for deterministic environments. For stochastic ones, use the count model above, or sample from a learned distribution.

**Prioritized sweeping** ([Moore and Atkeson 1993](#references)) makes planning less wasteful. Instead of picking pairs uniformly, keep a priority queue of pairs ordered by the size of their pending TD error |r + γ max_a′ Q(s′, a′) − Q(s, a)|, update the largest first, and then push the pairs that lead into the updated state (its predecessors) onto the queue. Planning effort then follows the places where values are changing instead of being spread evenly.

### Dyna-Q+: when the world changes

If the environment changes, the model is silently wrong: Dyna-Q keeps planning with a world that no longer exists, and an ε-greedy agent may never retest it. Dyna-Q+ gives each pair a planning bonus for neglect. If τ is the number of real steps since (s, a) was last tried, the planned reward is r + κ√τ with a small κ, and every action can be planned from any state already visited (untried ones default to "stay put, reward 0"). A pair ignored for a long time eventually looks attractive in planning and the agent goes to check. The bonus κ√τ exceeds a reward difference g after (g/κ)² steps.

### Learned dynamics for continuous states, and compounding error

For continuous states, a table is replaced by a regression: predict the next state from (state, action), for instance with a neural network trained on the squared error of the one-step prediction. One-step error is not what planning needs. A k-step prediction feeds its own output back in, so a small error is multiplied by the dynamics at every later step. For a linear system x' = a x with a model â, the k-step error is |aᵏ − âᵏ| |x₀|: bounded if both |a| and |â| are below 1, but growing geometrically if the system is unstable (|a| > 1), the case that matters for control. Worse, rolling out a model drives it into states that were rare in training, where it is least accurate.

Decision-time planning handles this by looking only a short horizon ahead and re-planning at every step (model predictive control, MPC): errors have little time to compound before the next real observation corrects the state.

## Build it

The code is in [`src/model_based_rl.py`](src/model_based_rl.py): a slippery gridworld as arrays, the count model, value iteration and exact policy evaluation, Dyna-Q and Dyna-Q+, two mazes, an inverted pendulum with a neural dynamics model and random-shooting MPC.

### Step 1: an exact answer to compare with

A 4 × 4 gridworld with a goal in the corner, −1 per step, and a "slip" that replaces the chosen move by a uniformly random one with probability 0.2. With γ = 0.95, value iteration on the true model gives the optimal value of the start state.

```python
import numpy as np
from model_based_rl import (slippery_grid, value_iteration, evaluate_greedy, evaluate_policy, sample_transitions,
                            fit_tabular_model, q_learning_pass)

gamma = 0.95
P, R, term = slippery_grid(4, slip=0.2)
S, A = R.shape
Q_star = value_iteration(P, R, term, gamma)
v_opt = evaluate_greedy(P, R, term, gamma, Q_star)[0]
print("optimal value of the start state:", round(float(v_opt), 3))
```

```text
optimal value of the start state: -6.189
```

### Step 2: learn the model, then plan with it

We draw n independent transitions (state-action pairs uniform, so exploration does not confound the comparison), fit the count model, run value iteration on it and evaluate the greedy policy in the true MDP. As a model-free reference, Q-learning gets the same transitions: one pass in random order, and 20 passes (replaying the data). Averages over 10 data sets; higher is better, the optimum is −6.189.

```python
print(f"{'n':>7}{'row L1 error':>14}{'model + VI':>12}{'Q, 1 pass':>11}{'Q, 20 passes':>14}")
for n in [200, 1000, 5000, 20000]:
    err, vm, v1, v20 = [], [], [], []
    for seed in range(10):
        s, a, r, s2 = sample_transitions(P, R, n, seed)
        P_hat, R_hat, _ = fit_tabular_model(s, a, r, s2, S, A, unseen_reward=-1.0)
        err.append(np.abs(P_hat - P)[~term].sum(axis=2).mean())
        vm.append(evaluate_greedy(P, R, term, gamma, value_iteration(P_hat, R_hat, term, gamma))[0])
        v1.append(evaluate_greedy(P, R, term, gamma, q_learning_pass(s, a, r, s2, term, gamma, 0.1, 1, S, A, seed))[0])
        v20.append(evaluate_greedy(P, R, term, gamma, q_learning_pass(s, a, r, s2, term, gamma, 0.1, 20, S, A, seed))[0])
    print(f"{n:>7}{np.mean(err):>14.3f}{np.mean(vm):>12.3f}{np.mean(v1):>11.3f}{np.mean(v20):>14.3f}")
```

```text
      n  row L1 error  model + VI  Q, 1 pass  Q, 20 passes
    200         0.454      -6.945    -18.910       -17.759
   1000         0.197      -6.230    -15.673        -6.240
   5000         0.087      -6.219     -6.667        -6.223
  20000         0.042      -6.212     -6.232        -6.212
```

The row error falls like 1/√n (about a factor 2 for every 4 times more data), as predicted. Planning with the fitted model is already near-optimal at 1,000 transitions, where one pass of Q-learning is far from it. That gap is the sample-efficiency argument for models: the model-based learner computes with every transition as often as it likes, the single-pass learner uses it once. The comparison is not a contest between families, though: 20 passes of Q-learning over the stored data, which is replay, catches up almost completely, and with 20,000 transitions all three agree. Dyna is the point where the two views meet: replaying stored experience and querying a model of it are close cousins. The unfair part of this table is that the data are i.i.d. and cover every pair; online, an agent must also find the data.

### Step 3: the value-error bound, numerically

For the uniform random policy, compare the true error ‖V̂ − V‖_∞ with the bound (ε_r + γ ε_P ‖V‖_∞)/(1 − γ), here with γ = 0.9.

```python
pi = np.full((S, A), 0.25)
g = 0.9
V = evaluate_policy(P, R, term, g, pi)
print(f"{'n':>7}{'eps_P':>8}{'true max error':>16}{'bound':>9}")
for n in [300, 3000, 30000]:
    s, a, r, s2 = sample_transitions(P, R, n, seed=n)
    P_hat, R_hat, _ = fit_tabular_model(s, a, r, s2, S, A)
    V_hat = evaluate_policy(P_hat, R_hat, term, g, pi)
    eps_r = np.abs(R_hat - R)[~term].max()
    eps_p = np.abs(P_hat - P).sum(axis=2)[~term].max()
    print(f"{n:>7}{eps_p:>8.3f}{np.abs(V_hat - V).max():>16.3f}{(eps_r + g * eps_p * np.abs(V).max()) / (1 - g):>9.1f}")
```

```text
      n   eps_P  true max error    bound
    300   1.800           1.193    151.6
   3000   0.327           0.120     27.6
  30000   0.079           0.074      6.7
```

The bound holds in all three rows and is very loose (the bound uses the worst (s, a) row for ε_P and assumes every row's error points in the direction that hurts V most; real errors are mostly in mixed directions and partly cancel). What it gets right is the scaling: both sides shrink with the model error.

### Step 4: Dyna-Q on a maze

A 6 × 9 maze with walls and reward 1 on reaching the goal, a layout in the spirit of Sutton and Barto's Example 8.1 (not copied from their figure). The shortest path from start to goal takes 14 steps. We use α = 0.1, ε = 0.1, γ = 0.95 and n planning steps per real step, and report steps per episode averaged over 10 seeds.

```python
from model_based_rl import dyna_maze, dyna_q

print("shortest path:", dyna_maze().shortest_path_length(), "steps")
print(f"{'planning steps n':>17}" + "".join(f"{f'ep {e}':>9}" for e in [1, 2, 3, 10, 50]))
for n in [0, 5, 50]:
    curves = np.array([dyna_q(dyna_maze(), 20000, n, seed=s, max_episodes=50)[1][:50] for s in range(10)])
    print(f"{n:>17}" + "".join(f"{curves[:, e - 1].mean():>9.1f}" for e in [1, 2, 3, 10, 50]))
```

```text
shortest path: 14 steps
 planning steps n     ep 1     ep 2     ep 3    ep 10    ep 50
                0    641.7    605.0    361.7    125.1     17.6
                5    635.8    186.3     50.4     17.4     15.2
               50    736.0     40.0     19.3     16.3     16.7
```

The first episode is long for every n: nothing is known yet. After that, planning matters enormously. With n = 0 the reward information crawls backwards one step per visit; with n = 50 one real episode lets the planning updates spread the value of the goal across the whole path, and the second episode is already short. All three eventually settle near the optimum (the extra steps above 14 come from ε-greedy exploration). The cost is computation, 51 updates per real step instead of one.

### Step 5: a world that changes

Sutton and Barto's Example 8.2 setting: a wall splits the maze and has one gap. After 1,000 real steps the gap closes and another opens at the other end. We run 3,000 steps with α = 1 (the model is deterministic), n = 10 and average cumulative reward over 10 seeds. Dyna-Q+ uses κ = 0.001.

```python
from model_based_rl import BlockingMaze

print(f"{'':>10}" + "".join(f"{f'step {t}':>12}" for t in [1000, 2000, 3000]))
for name, kappa in [("Dyna-Q", 0.0), ("Dyna-Q+", 1e-3)]:
    cum = np.array([dyna_q(BlockingMaze(1000), 3000, 10, alpha=1.0, kappa=kappa, seed=s)[2] for s in range(10)]).mean(axis=0)
    print(f"{name:>10}" + "".join(f"{cum[t - 1]:>12.1f}" for t in [1000, 2000, 3000]))
```

```text
             step 1000   step 2000   step 3000
    Dyna-Q        44.5        52.0        67.2
   Dyna-Q+        61.6        93.6       142.2
```

Right after the change both agents earn little, because the old path is blocked and the new one is long. Dyna-Q+ is ahead before the change (its bonus also drives exploration of the initial maze) and gains far more afterwards: 80.6 against 22.7 in the last 2,000 steps. The mechanism is the one described above: Dyna-Q's model keeps saying that the old route works until a real step contradicts it, while the bonus keeps sending Dyna-Q+ back to pairs it has neglected, which is how it finds the new gap sooner (we measured the totals, not the moment of discovery). This is one maze with one κ; the bonus is not free, because it costs reward when the world does not change.

### Step 6: a neural dynamics model and compounding error

An inverted pendulum, θ = 0 upright, ω' = 10 sin θ − 0.2 ω + u with torque u in [−6, 6], simulated with a time step of 0.05. Left alone, it falls over. We collect 4,000 random transitions, fit a small network (two hidden layers of 64 tanh units) to predict the next state, then compare its open-loop predictions with the truth when both follow the same random action sequence from a start with |θ| ≤ 0.4.

```python
from model_based_rl import Pendulum, collect_pendulum_data, fit_dynamics, rollout_error

state, u, nxt = collect_pendulum_data(4000, seed=0)
model, loss = fit_dynamics(state, u, nxt, epochs=250)
print(f"final training MSE per step: {loss:.1e}")

rng = np.random.default_rng(7)
s0 = np.stack([rng.uniform(-0.4, 0.4, 200), np.zeros(200)], axis=1)
acts = rng.uniform(-6, 6, (200, 20))
err = rollout_error(model.step_batch, Pendulum.step_batch, s0, acts)
for k in [1, 5, 10, 15, 20]:
    print(f"mean state error after {k:>2} steps: {err[k - 1]:.4f}")
```

```text
final training MSE per step: 5.2e-05
mean state error after  1 steps: 0.0067
mean state error after  5 steps: 0.0243
mean state error after 10 steps: 0.0551
mean state error after 15 steps: 0.1399
mean state error after 20 steps: 0.5996
```

The error after one step is tiny and it grows about a hundredfold over 20 steps. Two effects plausibly contribute: the unstable dynamics amplify any error, and the random actions push the state toward regions that the training data (uniform in θ ∈ [−1, 1]) covered thinly. The one-step training loss gives no hint of this.

### Step 7: planning at decision time

Random-shooting MPC: at each real step, sample 200 random action sequences of length 15, roll each out with the model, add up the cost θ² + 0.1 ω² + 0.001 u², apply the first action of the best sequence, and re-plan at the next step. We compare no control, MPC with the true dynamics and MPC with the learned model. Cost is summed over 100 steps (lower is better), for five different start angles.

```python
from model_based_rl import random_shooting, run_controller

rng = np.random.default_rng(0)
controllers = {"no control": lambda s: 0.0,
               "MPC, true dynamics": lambda s: random_shooting(Pendulum.step_batch, s, 15, 200, rng),
               "MPC, learned model": lambda s: random_shooting(model.step_batch, s, 15, 200, rng)}
for name, ctrl in controllers.items():
    costs = [run_controller(ctrl, 100, seed) for seed in range(5)]
    print(f"{name:>20}: mean total cost {np.mean(costs):8.1f}   per start: {np.round(costs, 1).tolist()}")
```

```text
          no control: mean total cost   1178.2   per start: [1203.9, 879.0, 1254.3, 1276.8, 1277.0]
  MPC, true dynamics: mean total cost      1.6   per start: [1.2, 1.0, 1.3, 2.5, 2.2]
  MPC, learned model: mean total cost      1.9   per start: [0.9, 0.8, 1.2, 2.3, 4.1]
```

The learned model is imperfect over 20 steps, yet MPC with it stabilises the pendulum almost as well as with the true dynamics (one of the five starts is worse, 4.1 against 2.2). Replanning at every step means each plan is short and is re-anchored to the real state. This is the idea behind model-based methods that use learned networks (probabilistic ensembles with MPC, [Chua et al. 2018](#references)): use the model for short, repeated lookahead. Tree search ([4.4](../../04-roots-of-ai/04-monte-carlo-tree-search/README.md)) is the same decision-time planning for discrete actions, with UCB1 in place of random sampling, and in AlphaZero a learned network guides it ([Silver et al. 2018](#references)).

## Use it

The standard library offers no RL planner, but it does offer a second regression engine for the dynamics model. Fit scikit-learn's `MLPRegressor` on the same transitions, with the same architecture, and compare its rollout errors with those of our PyTorch model.

```python
from sklearn.neural_network import MLPRegressor

scale = np.array([1.0, 2.0, 6.0])
sk = MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh", max_iter=500, learning_rate_init=3e-3,
                  random_state=0).fit(np.column_stack([state, u]) / scale, (nxt - state) * 10)

def sk_step(s, uu):
    uu = np.clip(uu, -6, 6)
    return s + sk.predict(np.column_stack([s, uu]) / scale) / 10

err_sk = rollout_error(sk_step, Pendulum.step_batch, s0, acts)
print(f"{'k':>4}{'torch model':>14}{'sklearn model':>15}")
for k in [1, 5, 10, 20]:
    print(f"{k:>4}{err[k - 1]:>14.4f}{err_sk[k - 1]:>15.4f}")
```

```text
   k   torch model  sklearn model
   1        0.0067         0.0038
   5        0.0243         0.0137
  10        0.0551         0.0330
  20        0.5996         0.7468
```

Two different libraries and training procedures give the same pattern: a one-step error of about 10⁻³ to 10⁻² and a rollout error that grows quickly with the horizon. Compounding error is a property of the problem, not of one implementation. (The factor 10 in the target only rescales the small state changes so that both optimisers see numbers of order 1.)

## Common mistakes

- **Judging a model by its one-step error.** Planning chains predictions. Always measure multi-step rollout error, on states from the planner's distribution rather than the training distribution.
- **Planning for too long with an imperfect model.** The value error bound grows with 1/(1 − γ), and an optimiser actively seeks out the model's mistakes. Use short horizons, re-plan often, or limit planning to states near real experience.
- **Using a deterministic last-seen model in a stochastic environment.** It remembers only the most recent outcome. Use counts (or a learned distribution), and in a changing environment decide how fast old data should be forgotten.
- **Counting only gradient or update steps when comparing sample efficiency.** Dyna with n = 50 does 51 updates per real step. State the number of real interactions, and the extra computation, separately.
- **Believing a model is a free simulator.** With no real step involved, nothing tells the agent that the model is wrong about a pair it has never tried. Exploration (and bonuses like Dyna-Q+'s) is still needed.

## Summary

- A model predicts the next state and reward. It can feed background planning (Dyna: extra Q-updates on simulated transitions) or decision-time planning (tree search, random-shooting MPC).
- A count model has row error ∝ 1/√N. A model error ε turns into a value error of at most (ε_r + γ ε_P ‖V‖_∞)/(1 − γ): it is amplified by the effective horizon.
- Dyna-Q with n planning steps per real step learns far faster than Q-learning in the number of real steps, at the cost of computation; with n = 0 it is Q-learning.
- A deterministic model is wrong when the world changes. Dyna-Q+ adds κ√τ to planned rewards of neglected pairs so the agent re-tests them.
- For learned continuous models, one-step error says little about long rollouts, where errors compound, especially for unstable dynamics. Short-horizon re-planning (MPC) limits the damage.
- Landmarks that plan with learned models: PETS ([Chua et al. 2018](#references)), MBPO ([Janner et al. 2019](#references)), Dreamer ([Hafner et al. 2020](#references)) and MuZero ([Schrittwieser et al. 2020](#references)).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Sutton, R. S. (1990). Integrated architectures for learning, planning, and reacting based on approximating dynamic programming. *Proceedings of the 7th International Conference on Machine Learning*, 216–224.
- Moore, A. W., Atkeson, C. G. (1993). Prioritized sweeping: reinforcement learning with less data and less real time. *Machine Learning*, 13, 103–130.
- Sutton, R. S., Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press. Chapter 8, "Planning and Learning with Tabular Methods". http://incompleteideas.net/book/the-book-2nd.html
- Chua, K., Calandra, R., McAllister, R., Levine, S. (2018). Deep reinforcement learning in a handful of trials using probabilistic dynamics models. *NeurIPS 2018*. https://arxiv.org/abs/1805.12114
- Janner, M., Fu, J., Zhang, M., Levine, S. (2019). When to trust your model: model-based policy optimization. *NeurIPS 2019*. https://arxiv.org/abs/1906.08253
- Hafner, D., Lillicrap, T., Ba, J., Norouzi, M. (2020). Dream to control: learning behaviors by latent imagination. *ICLR 2020*. https://arxiv.org/abs/1912.01603
- Silver, D., et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play. *Science*, 362(6419), 1140–1144. https://doi.org/10.1126/science.aar6404
- Schrittwieser, J., et al. (2020). Mastering Atari, Go, chess and shogi by planning with a learned model. *Nature*, 588, 604–609. https://doi.org/10.1038/s41586-020-03051-4
