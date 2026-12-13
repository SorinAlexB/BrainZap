# 11.2 Markov decision processes

> Track: **Core** · Time: ~75 min · Prerequisites: [11.1 Multi-armed bandits](../01-bandits/README.md), [2.4 Linear systems and inverses](../../02-math-foundations/04-linear-systems-and-inverses/README.md), [3.4 Expectation, variance, covariance](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md)
>
> You will be able to: write a problem as an MDP, derive the Bellman expectation equation, compute a policy's exact value function by solving a linear system, and check it against simulation.

**Origin.** Richard Bellman studied sequential decision problems and the recursive equation that now carries his name in *Dynamic Programming* ([Bellman 1957](#references)). Ronald Howard's *Dynamic Programming and Markov Processes* ([Howard 1960](#references)) gave the Markov decision process its standard form and introduced policy iteration.

## Why this matters

In a bandit, today's action has no effect on tomorrow's options. Most real problems are not like that. A recommendation changes what the user does next; a robot's step changes where it stands; a chess move changes the board; a language model's next token changes the context for every later token. To decide well you must weigh immediate reward against where an action leads. The Markov decision process (MDP) is the language every RL algorithm in this part, and RLHF for language models in [12.14](../../12-llms/14-rlhf/README.md), is written in. The Bellman equation is the one formula you will see in every chapter that follows.

## Intuition

An agent and an environment take turns:

```mermaid
flowchart LR
    Agent -- "action A_t" --> Env[Environment]
    Env -- "reward R_t+1, next state S_t+1" --> Agent
```

At each step the agent sees a **state**, chooses an **action**, and receives a **reward** and a new state. Its goal is the largest total reward over time, not the largest next reward.

A concrete MDP: a 4 × 4 grid. The top-left and bottom-right cells are exits. Every move costs −1, so the agent wants to leave quickly. A move into a wall leaves it where it is.

```text
 T   1   2   3
 4   5   6   7
 8   9  10  11
12  13  14   T
```

Suppose the agent moves completely at random. How many steps, on average, does it take from cell 1? A good guess is "a few"; the true answer, which we will compute exactly, is 14. From cell 3 it is 22. The **value function** is this kind of number for every state: the expected total reward from that state onward under a given way of behaving.

Here is the key observation that makes values computable. From cell 1 the random agent pays −1 for one move and then lands in cell 0 (exit), 1 (bumped into the wall), 2 or 5, each with probability 1/4. So

```text
v(1) = −1 + (1/4)(v(0) + v(1) + v(2) + v(5))
```

Check it with the values we will find: −1 + (0 − 14 − 20 − 18)/4 = −1 − 13 = −14. One such equation per state gives 14 linear equations in 14 unknowns.

## The idea, precisely

### The MDP

A finite MDP has:

- a finite set of states S and of actions A;
- transition probabilities p(s′ | s, a) = P(S_{t+1} = s′ | S_t = s, A_t = a);
- expected rewards r(s, a) = E[R_{t+1} | S_t = s, A_t = a];
- a discount factor γ ∈ [0, 1].

The **Markov property** is the assumption behind the name: the next state and reward depend only on the current state and action, not on the earlier history. If they do depend on history, put the relevant history into the state (for example, stack the last four video frames, as DQN does in [11.5](../05-q-learning-and-dqn/README.md)).

### Return and discounting

The **return** from time t is the discounted sum of future rewards,

```text
G_t = R_{t+1} + γ R_{t+2} + γ² R_{t+3} + ... = Σ_{k≥0} γ^k R_{t+k+1}
```

and it satisfies the recursion G_t = R_{t+1} + γ G_{t+1}. With γ < 1 and rewards bounded by R_max in absolute value, |G_t| ≤ R_max / (1 − γ), the sum of a geometric series. γ = 0 makes the agent care only about the next reward (a bandit); γ close to 1 makes it far-sighted. A task that ends, such as a game or the grid above, is **episodic**: it reaches a **terminal state**, after which all rewards are 0, and γ = 1 is allowed when every episode ends.

### Policies and value functions

A **policy** π(a | s) is the probability of choosing action a in state s. Its **state-value function** and **action-value function** are

```text
v_π(s)    = E_π[ G_t | S_t = s ]
q_π(s, a) = E_π[ G_t | S_t = s, A_t = a ]
```

v_π(s) is the expected return starting in s and following π. q_π(s, a) is the expected return if you first take action a, then follow π.

### The Bellman expectation equation

Start from the recursion for the return and condition on the first action and next state:

```text
v_π(s) = E_π[ R_{t+1} + γ G_{t+1} | S_t = s ]
       = Σ_a π(a|s) [ r(s, a) + γ Σ_{s′} p(s′|s, a) E_π[ G_{t+1} | S_{t+1} = s′ ] ]
       = Σ_a π(a|s) [ r(s, a) + γ Σ_{s′} p(s′|s, a) v_π(s′) ]
```

The middle line splits the expectation by what happens at the first step. The last line uses the Markov property: once you are in s′, the expected future return does not depend on how you got there, so it is v_π(s′). The same steps give the pair

```text
q_π(s, a) = r(s, a) + γ Σ_{s′} p(s′|s, a) v_π(s′)
v_π(s)    = Σ_a π(a|s) q_π(s, a)
```

### Matrix form and the exact solution

Average over the policy: P_π(s, s′) = Σ_a π(a|s) p(s′|s, a) is the state-to-state transition matrix under π, and r_π(s) = Σ_a π(a|s) r(s, a) is the expected one-step reward. The Bellman expectation equation for all states at once is

```text
v = r_π + γ P_π v      so      (I − γ P_π) v = r_π      and      v_π = (I − γ P_π)⁻¹ r_π
```

The inverse exists when γ < 1: every row of P_π sums to 1, so no eigenvalue of P_π has absolute value above 1, and every eigenvalue of γ P_π has absolute value at most γ < 1, which means 1 is not an eigenvalue of γP_π and I − γ P_π is invertible. For γ = 1 in an episodic task, drop the terminal states (their value is 0) and keep the block Q of P_π among the other states. If the policy reaches a terminal state with probability 1 from every state, the probability of still being in play after k steps, given by the rows of Q^k, goes to 0. Then I + Q + Q² + ... converges to (I − Q)⁻¹ (the expected number of visits to each state), and the system is again solvable. A policy that can loop forever without reaching an exit makes I − Q singular when γ = 1 (exercise 3).

Solving the system costs O(|S|³) with a dense solver, so this is the method of choice for up to a few thousand states. Beyond that, [11.3](../03-dynamic-programming-for-rl/README.md) iterates the equation instead, and when the model p is unknown, [11.4](../04-monte-carlo-and-td/README.md) estimates the values from experience.

### Optimality

Policy π is at least as good as π′ if v_π(s) ≥ v_π′(s) in every state. For finite MDPs there is always an **optimal policy** π* that is at least as good as every other policy in every state, and there is always a deterministic one (for γ < 1, or for γ = 1 when policies are guaranteed to terminate). Its values v* = v_π* satisfy the **Bellman optimality equation**

```text
v*(s)    = max_a [ r(s, a) + γ Σ_{s′} p(s′|s, a) v*(s′) ]
q*(s, a) = r(s, a) + γ Σ_{s′} p(s′|s, a) max_{a′} q*(s′, a′)
```

Because of the max, this system is not linear. [11.3](../03-dynamic-programming-for-rl/README.md) solves it. Once you have q*, acting optimally is easy: in each state pick argmax_a q*(s, a).

## Build it

The code lives in [`src/mdp_core.py`](src/mdp_core.py).

### Step 1: a two-state example by hand

A process with no choices (a Markov reward process). In state 0 you get reward 2, then stay with probability 0.5 or move to state 1. In state 1 you get 0 and always return to state 0. With γ = 0.9 the Bellman equations are

```text
v0 = 2 + 0.9 (0.5 v0 + 0.5 v1)
v1 = 0 + 0.9 v0
```

Substitute the second into the first: v0 = 2 + 0.45 v0 + 0.405 v0, so v0 = 2 / 0.145 ≈ 13.793 and v1 = 0.9 v0 ≈ 12.414. The same answer from the matrix form:

```python
import numpy as np

P = np.array([[0.5, 0.5],
              [1.0, 0.0]])
r = np.array([2.0, 0.0])
gamma = 0.9
v = np.linalg.solve(np.eye(2) - gamma * P, r)
print(v.round(3))
print("Bellman residual:", np.abs(v - (r + gamma * P @ v)).max())
```

```text
[13.793 12.414]
Bellman residual: 0.0
```

The residual is the gap between the two sides of v = r + γPv: zero (to rounding) means v solves the equation.

### Step 2: the gridworld as arrays

Store an MDP as two arrays: `P[s, a, s2]` = p(s2 | s, a) and `R[s, a]` = r(s, a). Terminal states loop to themselves with reward 0.

```python
def gridworld(n=4, gamma=1.0):
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]      # up, right, down, left
    S, A = n * n, 4
    P, R = np.zeros((S, A, S)), np.zeros((S, A))
    terminal = np.zeros(S, bool)
    terminal[[0, S - 1]] = True
    for s in range(S):
        row, col = divmod(s, n)
        for a, (dr, dc) in enumerate(moves):
            if terminal[s]:
                P[s, a, s] = 1.0
                continue
            r2, c2 = row + dr, col + dc
            s2 = r2 * n + c2 if 0 <= r2 < n and 0 <= c2 < n else s
            P[s, a, s2] = 1.0
            R[s, a] = -1.0
    return P, R, terminal


P, R, terminal = gridworld()
print("shape of P:", P.shape, " every row sums to 1:", np.allclose(P.sum(axis=2), 1))
print("from cell 1, action 'up' leads to cell", P[1, 0].argmax(), "with reward", R[1, 0])
```

```text
shape of P: (16, 4, 16)  every row sums to 1: True
from cell 1, action 'up' leads to cell 1 with reward -1.0
```

### Step 3: exact policy evaluation

Average P and R over the policy to get P_π and r_π, drop the terminal states, and solve (I − γP_π)v = r_π. `np.einsum("sa,sat->st", pi, P)` computes Σ_a π(a|s) P(s, a, t) for every s and t.

```python
def evaluate_exact(P, R, pi, gamma, terminal):
    P_pi = np.einsum("sa,sat->st", pi, P)
    r_pi = (pi * R).sum(axis=1)
    live = ~terminal
    v = np.zeros(len(r_pi))
    A = np.eye(live.sum()) - gamma * P_pi[np.ix_(live, live)]
    v[live] = np.linalg.solve(A, r_pi[live])
    return v


random_pi = np.full((16, 4), 0.25)
v_random = evaluate_exact(P, R, random_pi, 1.0, terminal)
print(v_random.reshape(4, 4))
```

```text
[[  0. -14. -20. -22.]
 [-14. -18. -20. -20.]
 [-20. -20. -18. -14.]
 [-22. -20. -14.   0.]]
```

These match the values in Sutton and Barto's Figure 4.1. The random walker needs 22 steps on average from the two corners far from the exits.

### Step 4: check against simulation

The value is an expectation of returns, so averaging many sampled returns must approach it. The module's `mc_value_estimate` plays episodes with the policy and returns the mean return and its standard error.

```python
from mdp_core import TabularMDP, mc_value_estimate

mdp = TabularMDP(P, R, gamma=1.0, terminal=terminal)
for s in [1, 3, 5]:
    mean, se = mc_value_estimate(mdp, random_pi, s, episodes=2000, seed=s)
    print(f"state {s}: exact {v_random[s]:6.1f}   simulated {mean:6.2f} ± {se:.2f}")
```

```text
state 1: exact  -14.0   simulated -14.03 ± 0.39
state 3: exact  -22.0   simulated -21.35 ± 0.40
state 5: exact  -18.0   simulated -17.52 ± 0.38
```

Each simulated mean is within two standard errors of the exact value, as it should be about 95% of the time. Simulation needs thousands of episodes to get within half a step; the linear solve is exact and instant. That is the payoff of knowing the model.

### Step 5: action values and a better policy

q_π(s, a) = r(s, a) + γ Σ p(s′|s, a) v_π(s′) is a matrix product. From cell 1, compare the four moves under the random policy's values:

```python
q_random = R + 1.0 * P @ v_random           # (16, 4, 16) @ (16,) -> (16, 4)
print("q(1, a) for up, right, down, left:", q_random[1])
print("check v = sum_a pi q:", np.allclose((random_pi * q_random).sum(axis=1), v_random))
```

```text
q(1, a) for up, right, down, left: [-15. -21. -19.  -1.]
check v = sum_a pi q: True
```

Moving left (into the exit) is worth −1; moving right is worth −21. So the random policy is easy to improve: in every state take the action with the largest q. Evaluate that greedy policy exactly:

```python
greedy_pi = np.zeros((16, 4))
greedy_pi[np.arange(16), q_random.argmax(axis=1)] = 1.0
v_greedy = evaluate_exact(P, R, greedy_pi, 1.0, terminal)
print(v_greedy.reshape(4, 4))
```

```text
[[ 0. -1. -2. -3.]
 [-1. -2. -3. -2.]
 [-2. -3. -2. -1.]
 [-3. -2. -1.  0.]]
```

The value of each cell is now minus its distance to the nearest exit, which is the best possible: one greedy step turned the uniform random policy into an optimal one. That is lucky here; in general you must alternate evaluation and greedy improvement several times, which is policy iteration in [11.3](../03-dynamic-programming-for-rl/README.md).

## Use it

For large state spaces P_π is sparse: each state leads to only a few next states. SciPy's sparse solver handles tens of thousands of states where a dense 10⁴ × 10⁴ matrix would already need 800 MB. Here a 40 × 40 grid (1,600 states) with γ = 0.95, solved both ways:

```python
import time
from scipy import sparse
from scipy.sparse.linalg import spsolve
from mdp_core import gridworld, uniform_policy

big = gridworld(n=40, gamma=0.95)
pi = uniform_policy(big.n_states, 4)

t0 = time.perf_counter()
v_dense = big.evaluate_exact(pi)
t_dense = time.perf_counter() - t0

P_pi, r_pi = big.policy_matrices(pi)
live = ~big.terminal
A = sparse.identity(live.sum(), format="csr") - big.gamma * sparse.csr_matrix(P_pi[np.ix_(live, live)])
t0 = time.perf_counter()
v_sparse = np.zeros(big.n_states)
v_sparse[live] = spsolve(A.tocsc(), r_pi[live])
t_sparse = time.perf_counter() - t0

print("dense and sparse agree:", np.allclose(v_dense, v_sparse, atol=1e-10))
print(f"nonzeros in P_pi: {np.count_nonzero(P_pi)} of {P_pi.size}")
print(f"dense {t_dense:.2f} s, sparse {t_sparse:.3f} s (timings vary)")
```

```text
dense and sparse agree: True
nonzeros in P_pi: 6392 of 2560000
dense 2.82 s, sparse 0.007 s (timings vary)
```

The absolute times depend on the machine and thread count (this run was single-threaded); what matters is the gap, which grows because a dense solve costs O(|S|³) while a sparse solve costs roughly in proportion to the number of nonzeros.

(Building the dense P_π first, as here, defeats the point at real scale: a production version builds the sparse matrix directly.)

Most RL code talks to environments through the interface of the Gymnasium library (the maintained successor of OpenAI Gym). It is not installed for this book, and the chapters that follow write small environments with the same two methods:

```python
# no-run: optional, needs `pip install gymnasium`
import gymnasium as gym

env = gym.make("FrozenLake-v1")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
# terminated: reached a terminal state; truncated: stopped by a time limit
# For tabular environments, env.unwrapped.P[s][a] lists (prob, next_state, reward, done)
```

## Common mistakes

- **Forgetting the terminal states with γ = 1.** If terminal states stay in the linear system with a self-loop, the matrix I − P_π is singular and `np.linalg.solve` fails or returns garbage. Remove them, or give them value 0 explicitly.
- **Confusing v and q.** v_π(s) averages over the policy's actions; q_π(s, a) fixes the first action. Choosing actions needs q (or v plus the model), because v alone does not say which action leads where.
- **Mixing up the reward timing.** In this book the reward for the transition from S_t with A_t is R_{t+1}. Off-by-one errors here shift every return by a step and break the Bellman recursion.
- **Assuming the Markov property holds.** A single video frame does not show velocity; a position without a velocity is not Markov for a moving object. If the future depends on history the state leaves out, value estimates will be biased however much data you collect.
- **Choosing γ as a free hyperparameter without thinking.** γ changes the problem itself, not just learning speed. With γ = 0.5 a reward 10 steps away is worth 0.1% of an immediate one.

## Summary

- An MDP is (S, A, p, r, γ); the Markov property says the next state and reward depend only on the current state and action.
- The return G_t = R_{t+1} + γ G_{t+1}; the value v_π(s) = E_π[G_t | S_t = s], and q_π(s, a) fixes the first action.
- Bellman expectation: v_π(s) = Σ_a π(a|s)[r(s, a) + γ Σ p(s′|s, a) v_π(s′)]; in matrix form v_π = (I − γ P_π)⁻¹ r_π, exact for small MDPs.
- Bellman optimality: v*(s) = max_a [r(s, a) + γ Σ p(s′|s, a) v*(s′)]; it is nonlinear, and acting greedily on q* is optimal.
- Simulated returns average to v_π, which is how later chapters learn values without knowing p.

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Sutton, R. S., Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press. Chapter 3, "Finite Markov Decision Processes", and Example 4.1. http://incompleteideas.net/book/the-book-2nd.html
- Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.
- Howard, R. A. (1960). *Dynamic Programming and Markov Processes*. MIT Press.
- Puterman, M. L. (1994). *Markov Decision Processes: Discrete Stochastic Dynamic Programming*. Wiley. https://doi.org/10.1002/9780470316887
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 19, "Reinforcement Learning", section on Markov decision processes.
- Farama Foundation. Gymnasium documentation, Env API. https://gymnasium.farama.org/api/env/
