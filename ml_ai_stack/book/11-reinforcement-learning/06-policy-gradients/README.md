# 11.6 Policy gradients and REINFORCE

> Track: **Core** · Time: ~80 min · Prerequisites: [11.2 Markov decision processes](../02-markov-decision-processes/README.md), [11.4 Monte Carlo and temporal-difference learning](../04-monte-carlo-and-td/README.md), [8.4 An autograd engine from scratch](../../08-deep-learning-core/04-autograd-from-scratch/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md)
>
> You will be able to: derive the policy-gradient estimator with the log-derivative trick, explain why a baseline leaves it unbiased but lowers its variance, verify the estimator against an exact gradient on a softmax bandit, and train a tabular policy with REINFORCE.

**Origin.** Williams ([1992](#references)) introduced the REINFORCE family: a class of algorithms that follow an unbiased estimate of the gradient of expected reward, with no model and no value function required. The policy gradient theorem, which gives the same gradient for the long-run objective of an MDP with a form that works with function approximation, is from Sutton, McAllester, Singh and Mansour ([2000](#references)).

## Why this matters

Q-learning ([11.5](../05-q-learning-and-dqn/README.md)) learns values and acts by taking the argmax. That is awkward when the actions are continuous, when the best policy is stochastic, or when you want to change the policy a little at a time. Policy-gradient methods skip the argmax: they parameterise the policy directly and push its parameters uphill on expected return. The same estimator, with a learned baseline, is what trains the policy in PPO ([11.7](../07-actor-critic-and-ppo/README.md)) and in RLHF of language models, where the "action" is the next token.

## Intuition

A policy is a dial setting. Try it, see how well the episode went, and nudge the dial so that the actions taken become more likely if the episode was good and less likely if it was bad. The size of the nudge is the return. That is REINFORCE.

Two problems appear at once.

1. A return is noisy. One lucky episode raises the probability of everything that happened in it, including the mistakes.
2. If every return is positive (or every return is negative), every action taken gets pushed in the same direction. Only the sampling frequencies keep the policy from simply growing in all directions. Subtracting a baseline, a typical return, turns "good" into "better than usual" and "bad" into "worse than usual".

The mathematics shows the nudge is, on average, exactly the gradient of expected return, and that subtracting a baseline does not change that average.

## The idea, precisely

### The objective

A policy π_θ(a | s) with parameters θ generates trajectories τ = (S_0, A_0, R_1, S_1, A_1, ..., S_T). The probability of a trajectory is

```text
p_θ(τ) = p(S_0) · Π_t π_θ(A_t | S_t) · P(S_{t+1} | S_t, A_t)
```

and the objective is the expected return, J(θ) = E_{τ ~ p_θ}[ R(τ) ], where R(τ) is the (possibly discounted) sum of rewards.

### The log-derivative trick

We want ∇_θ J = ∇_θ Σ_τ p_θ(τ) R(τ). The reward R(τ) does not depend on θ once τ is fixed, so only p_θ(τ) is differentiated. For any positive function p, ∇p = p ∇log p, because ∇log p = ∇p / p. Therefore

```text
∇J = Σ_τ ∇p_θ(τ) R(τ) = Σ_τ p_θ(τ) ∇log p_θ(τ) R(τ) = E[ R(τ) ∇log p_θ(τ) ]
```

This is an expectation again, so we can estimate it by sampling. And ∇log p_θ(τ) is easy: log p_θ(τ) is a sum, and the initial-state and transition terms do not contain θ, so their gradients vanish:

```text
∇log p_θ(τ) = Σ_t ∇log π_θ(A_t | S_t)
```

No model of the environment is needed. The result:

```text
∇J = E[ ( Σ_t ∇log π_θ(A_t | S_t) ) · R(τ) ]
```

### Using only the future (causality)

An action cannot change rewards that came before it. For k ≤ t, the reward R_k arrives before A_t is chosen, so E[ R_k ∇log π(A_t | S_t) ] = E[ R_k · E[ ∇log π(A_t | S_t) | history up to S_t ] ], and the inner expectation is 0 (shown next). Dropping those terms leaves the version used in practice, with the return-to-go G_t = R_{t+1} + γ R_{t+2} + ...:

```text
∇J = E[ Σ_t G_t ∇log π_θ(A_t | S_t) ]
```

The **policy gradient theorem** ([Sutton et al. 2000](#references)) states the same result without trajectories: ∇J ∝ Σ_s d_π(s) Σ_a q_π(s, a) ∇π_θ(a | s), where d_π(s) is how often π visits state s (discounted for γ < 1). Writing ∇π = π ∇log π turns the sum over a into an expectation over the action actually taken, and q_π(S_t, A_t) is estimated without bias by the sampled return G_t. That is why E[ Σ_t G_t ∇log π_θ(A_t | S_t) ] is the gradient.

(With discounting the exact gradient of E[G_0] carries a factor γ^t on each term; many implementations drop it, which optimises a slightly different quantity. Our code keeps the factor.)

### The expected score is zero, so baselines are free

For any state s, Σ_a π_θ(a | s) ∇log π_θ(a | s) = Σ_a ∇π_θ(a | s) = ∇ Σ_a π_θ(a | s) = ∇ 1 = 0. So for any b(s) that does not depend on the action,

```text
E_{A ~ π}[ b(S) ∇log π_θ(A | S) | S ] = b(S) · 0 = 0
```

and subtracting b(S_t) from G_t leaves the expected gradient unchanged. The best-known choice is b(s) = V(s), an estimate of the state's value; then G_t − V(S_t) measures how much better than expected this episode went from here. A baseline can reduce the variance a lot, but it must not depend on the action taken. A baseline that depends on A_t does bias the gradient.

### REINFORCE with baseline

```text
for each episode, sampled from π_θ:
    for each step t:
        θ ← θ + α γ^t (G_t − V(S_t)) ∇log π_θ(A_t | S_t)
        V(S_t) ← V(S_t) + α_v (G_t − V(S_t))
```

For a tabular softmax policy π(a | s) = softmax(θ_s)_a the score has a closed form, ∇_{θ_s} log π(a | s) = e_a − π(· | s), where e_a is the one-hot vector of a. So taking action a raises its logit and lowers all the others in proportion to their probabilities.

For **continuous actions** the policy is a density instead of a table. A common choice is a Gaussian, A ~ N(μ_θ(s), σ²), whose score is ∇_θ log π(a | s) = (a − μ_θ(s)) / σ² · ∇_θ μ_θ(s). The rest of the algorithm is unchanged: weight this score by G_t − b(S_t). An action that was above the mean and did well pulls μ_θ toward it; one that did badly pushes μ_θ away. PPO in [11.7](../07-actor-critic-and-ppo/README.md) and robot control use exactly this.

### A bandit where the exact gradient is known

Take a bandit with arm means μ_1..μ_k and a softmax policy over logits θ. Then J(θ) = Σ_a π_a μ_a, and since ∂π_a/∂θ_k = π_a (1[a = k] − π_k),

```text
∂J/∂θ_k = Σ_a μ_a π_a (1[a = k] − π_k) = π_k (μ_k − J)
```

This is the exact gradient, a formula we can compare against the sampled estimator R · (e_A − π). Worked example: two arms with means (1, 0) and θ = (0, 0). Then π = (½, ½), J = ½ and the exact gradient is (¼, −¼). The one-sample estimator is R (e_A − π): if arm 1 is pulled with reward 1 it gives (½, −½); if arm 2 is pulled it gives 0. Each happens with probability ½, so the average is ½ · (½, −½) = (¼, −¼). It matches.

## Build it

The code is in [`src/policy_gradient.py`](src/policy_gradient.py).

### Step 1: the exact bandit gradient, checked by finite differences

```python
import numpy as np
from policy_gradient import softmax, expected_return, exact_bandit_gradient, bandit_gradient_samples

means = np.array([1.0, 0.5, 0.0])
theta = np.array([0.2, -0.1, 0.3])
exact = exact_bandit_gradient(theta, means)

h = 1e-6
numeric = np.array([(expected_return(theta + h * np.eye(3)[k], means) -
                     expected_return(theta - h * np.eye(3)[k], means)) / (2 * h) for k in range(3)])
print("pi            :", softmax(theta).round(4))
print("J(theta)      :", round(expected_return(theta, means), 4))
print("formula       :", exact.round(6))
print("finite diff   :", numeric.round(6))
```

```text
pi            : [0.3514 0.2603 0.3883]
J(theta)      : 0.4815
formula       : [ 0.182178  0.00481  -0.186988]
finite diff   : [ 0.182178  0.00481  -0.186988]
```

### Step 2: the sampled estimator is unbiased

Draw 200,000 one-sample estimates (R − b) ∇log π(A), where each arm's reward is its mean plus Normal(0, 1) noise, and compare their average with the exact gradient. The baseline b is either 0 or J(θ). The last column is the total variance of the estimate, summed over the three coordinates.

```python
n = 200_000
J = expected_return(theta, means)
print("exact gradient:", exact.round(4))
for label, b in [("no baseline", 0.0), ("baseline = J", J)]:
    g = bandit_gradient_samples(theta, means, n, baseline=b, seed=1)
    se = g.std(axis=0) / np.sqrt(n)
    print(f"{label:>13}: mean {g.mean(axis=0).round(4)}  std. error {se.round(4)}  total variance {g.var(axis=0).sum():.2f}")
```

```text
exact gradient: [ 0.1822  0.0048 -0.187 ]
  no baseline: mean [ 0.1835  0.0045 -0.188 ]  std. error [0.0013 0.0011 0.0011]  total variance 0.86
 baseline = J: mean [ 0.1831  0.0044 -0.1875]  std. error [0.0011 0.001  0.0011]  total variance 0.70
```

Both averages agree with the exact gradient to within about a standard error, as the proof says. Now add 10 to every reward. The exact gradient does not change, since J − μ_k is unchanged, but the unbaselined estimator becomes much noisier because every sample is multiplied by about 10:

```python
shifted = means + 10.0
print("exact gradient (unchanged):", exact_bandit_gradient(theta, shifted).round(4))
for label, b in [("no baseline", 0.0), ("baseline = J", expected_return(theta, shifted))]:
    g = bandit_gradient_samples(theta, shifted, n, baseline=b, seed=1)
    print(f"{label:>13}: mean {g.mean(axis=0).round(3)}  total variance {g.var(axis=0).sum():.2f}")
```

```text
exact gradient (unchanged): [ 0.1822  0.0048 -0.187 ]
  no baseline: mean [ 0.19   0.007 -0.198]  total variance 73.27
 baseline = J: mean [ 0.183  0.004 -0.187]  total variance 0.70
```

The mean is the same; the variance is far larger without the baseline. The unbaselined version still converges, only with a much noisier path (a larger sample is needed for the same accuracy).

### Step 3: learning on the bandit

Stochastic gradient ascent with one sample per step. The "average" baseline is the running mean of earlier rewards: it does not depend on the action being updated, so it keeps the estimator unbiased.

```python
from policy_gradient import train_bandit_reinforce

for baseline in ["none", "average"]:
    p = [train_bandit_reinforce(means, 2000, lr=0.1, baseline=baseline, seed=s)[1][-1] for s in range(5)]
    print(f"{baseline:>8}: probability of the best arm after 2000 steps, 5 seeds:", np.round(p, 3))
```

```text
    none: probability of the best arm after 2000 steps, 5 seeds: [0.994 0.995 0.99  0.996 0.995]
 average: probability of the best arm after 2000 steps, 5 seeds: [0.993 0.994 0.99  0.988 0.996]
```

Both variants learn equally well here. Rewards are near 0 with small noise, so the variance the baseline removes is small (Step 2: total variance 0.86 against 0.70). The baseline matters when rewards are far from 0, as in Step 2's shifted case, and in the gridworld of Step 4.

### Step 4: REINFORCE on a small gridworld

A 4 × 4 grid with the start in the top-left corner and the goal in the bottom-right. Each step costs −1 and an episode is cut off after 30 steps, so the best possible return is −6 and a random walk usually does much worse. The policy is a table of logits, one row per cell. We average the training return of 10 seeds over windows of episodes.

```python
from policy_gradient import GridWorld, reinforce, greedy_episode_length

env = GridWorld()
windows = [(0, 100), (100, 200), (200, 400), (400, 700), (700, 1000)]
print(f"{'episodes':>14}" + "".join(f"{f'{a}-{b}':>10}" for a, b in windows))
for baseline in [True, False]:
    runs = [reinforce(env, 1000, baseline=baseline, seed=s) for s in range(10)]
    curve = np.array([r[2] for r in runs])
    print(f"{'baseline V(s)' if baseline else 'no baseline':>14}" +
          "".join(f"{curve[:, a:b].mean():>10.1f}" for a, b in windows))
    print(f"{'':>14}greedy path length per seed:", sorted(greedy_episode_length(env, r[0]) for r in runs))
```

```text
      episodes     0-100   100-200   200-400   400-700  700-1000
 baseline V(s)     -16.3      -8.0      -6.9      -6.5      -6.3
              greedy path length per seed: [6, 6, 6, 6, 6, 6, 6, 6, 6, 6]
   no baseline     -17.0      -9.5      -9.0      -8.7      -8.6
              greedy path length per seed: [6, 6, 6, 6, 6, 6, 6, 6, 6, 30]
```

With the learned baseline the policy gets close to the optimal return of −6 sooner. Without it, every return is negative, so every action taken is pushed down; the policy still learns because the actions that lead to short episodes are pushed down less, but more slowly and, in one seed, it ends up with a greedy policy that never reaches the goal within the limit (30 steps).

## Use it

PyTorch computes the score function for us. The usual implementation writes the loss −(G − b) log π(A | S) and lets autograd differentiate it. We check that it gives the closed-form gradient (G − b)(e_A − π) that we used above, and that autograd on J(θ) = π · μ gives the exact bandit gradient.

```python
import torch

logits = torch.tensor([0.2, -0.1, 0.3], requires_grad=True)
a, G, b = 2, 1.7, 0.4
log_prob = torch.distributions.Categorical(logits=logits).log_prob(torch.tensor(a))
loss = -(G - b) * log_prob                  # minimising this ascends (G - b) * log pi(a)
loss.backward()
manual = (G - b) * np.eye(3)[a] - (G - b) * softmax(logits.detach().numpy())
print("autograd gradient of the loss:", logits.grad.numpy().round(5))
print("minus the manual REINFORCE direction:", (-manual).round(5))

theta_t = torch.tensor([0.2, -0.1, 0.3], requires_grad=True)
J_t = torch.softmax(theta_t, 0) @ torch.tensor([1.0, 0.5, 0.0])
J_t.backward()
print("autograd dJ/dtheta:", theta_t.grad.numpy().round(6))
print("formula pi (mu - J):", exact.round(6))
```

```text
autograd gradient of the loss: [ 0.45678  0.33839 -0.79518]
minus the manual REINFORCE direction: [ 0.45678  0.33839 -0.79518]
autograd dJ/dtheta: [ 0.182178  0.00481  -0.186988]
formula pi (mu - J): [ 0.182178  0.00481  -0.186988]
```

## Common mistakes

- **Differentiating through the sampled action.** The sampling of A_t is not differentiable; the gradient flows through log π_θ(A_t | S_t), not through the action. In code, compute the log-probability of the action you took, multiply by the return, and treat that return as a constant.
- **A baseline that depends on the action.** b(S_t) is free; b(S_t, A_t) is not and introduces bias. A value baseline computed from the same sampled return (using G_t of this very step to build b) also correlates with the action.
- **Using the full-episode return for every step.** It is still unbiased, but earlier rewards add pure noise to later actions. Use the return-to-go.
- **Forgetting that the data are on-policy.** The gradient formula is an expectation under the current policy. Reusing old episodes after the policy has changed is not valid without correction (importance weights, or the clipping of PPO in [11.7](../07-actor-critic-and-ppo/README.md)).
- **Reading a single learning curve.** REINFORCE has high variance. Average over several seeds before claiming that one variant is better.

## Summary

- Policy-gradient methods change the policy parameters directly to increase J(θ) = E[return].
- The log-derivative trick ∇p = p ∇log p gives ∇J = E[ Σ_t G_t ∇log π_θ(A_t | S_t) ]; the transition model drops out.
- A baseline b(S_t) leaves the expectation unchanged, because the expected score E_A[∇log π(A | S)] is 0, and it can reduce variance greatly. Using V(s) as the baseline is the first step toward actor-critic methods.
- For a softmax policy, ∇ log π(a) = e_a − π. On a softmax bandit the exact gradient is π_k (μ_k − J), and the sample estimator averages to it.
- REINFORCE is unbiased but high-variance and needs complete episodes from the current policy.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8, 229–256. https://doi.org/10.1007/BF00992696
- Sutton, R. S., McAllester, D., Singh, S., Mansour, Y. (2000). Policy gradient methods for reinforcement learning with function approximation. *Advances in Neural Information Processing Systems 12*, 1057–1063.
- Sutton, R. S., Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press. Chapter 13, "Policy Gradient Methods". http://incompleteideas.net/book/the-book-2nd.html
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*, O'Reilly. Reinforcement learning chapter (policy gradients).
