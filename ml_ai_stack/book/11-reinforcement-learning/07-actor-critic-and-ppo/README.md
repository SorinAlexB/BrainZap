# 11.7 Actor-critic methods and PPO

> Track: **Deep** · Time: ~80 min · Prerequisites: [11.4 Monte Carlo and temporal-difference learning](../04-monte-carlo-and-td/README.md), [11.6 Policy gradients and REINFORCE](../06-policy-gradients/README.md), [8.4 An autograd engine from scratch](../../08-deep-learning-core/04-autograd-from-scratch/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md)
>
> You will be able to: derive generalized advantage estimation and check it against its definition, explain the bias-variance trade-off controlled by λ, write the PPO clipped objective and say exactly when its gradient vanishes, and train a tiny actor-critic with and without clipping.

**Origin.** Actor-critic architectures, with a learned critic that evaluates the actions of a separate policy, go back to Barto, Sutton and Anderson ([1983](#references)). Mnih et al. ([2016](#references)) trained actor-critic agents with several parallel workers (A3C); the synchronous variant is usually called A2C. Schulman, Moritz, Levine, Jordan and Abbeel ([2016](#references)) introduced generalized advantage estimation (GAE). Schulman, Wolski, Dhariwal, Radford and Klimov ([2017](#references)) introduced proximal policy optimization (PPO), a simpler relative of the trust-region method TRPO ([Schulman et al., 2015](#references)).

## Why this matters

REINFORCE ([11.6](../06-policy-gradients/README.md)) needs whole episodes and a noisy return for every update, and it throws each batch away after one gradient step. Actor-critic methods replace the sampled return by a learned estimate, which cuts the variance and lets you learn from incomplete episodes. PPO then lets you take several gradient steps on the same batch without the policy running away. PPO is one of the most widely used policy-gradient methods and is the algorithm behind many RLHF pipelines for language models ([12.14](../../12-llms/14-rlhf/README.md)). Knowing what the clip does, and what it does not do, is what lets you read its training logs.

## Intuition

In REINFORCE with a baseline, each action is scored by G_t − V(S_t): how much better the rest of the episode was than expected. G_t is a sum of many random rewards, so the score is noisy. An actor-critic uses a second network, the **critic**, to predict V. The first network, the **actor**, is the policy. Now the score can use the critic's prediction in place of most of the future: R_{t+1} + γ V(S_{t+1}) − V(S_t) looks only one step ahead. That is the TD error of [11.4](../04-monte-carlo-and-td/README.md).

There is a dial between the two extremes. One step ahead is low variance but is only as good as the critic. All the way to the end is unbiased but noisy. GAE blends them with one number λ.

PPO addresses a different problem. After a gradient step the policy has changed, so the batch you collected is no longer exactly on-policy. Reusing it is tempting (simulation is expensive) but a big step on stale data can wreck the policy. PPO measures how far each action's probability moved, the ratio r = π_new(a | s) / π_old(a | s), and stops rewarding further movement once r leaves [1 − ε, 1 + ε].

```mermaid
flowchart LR
    A[collect episodes with pi_old] --> B[critic: compute GAE advantages]
    B --> C[several epochs of minibatch steps on the clipped objective]
    C --> D[pi_old := pi_new]
    D --> A
```

## The idea, precisely

### The advantage

The advantage of an action is A_π(s, a) = Q_π(s, a) − V_π(s): how much better it is to take a in s than to follow π. The policy gradient can use it in place of G_t, because V_π(s) is a baseline that does not depend on the action ([11.6](../06-policy-gradients/README.md)):

```text
∇J = E[ Σ_t A_π(S_t, A_t) ∇log π_θ(A_t | S_t) ]
```

Given a critic V, define the TD error δ_t = R_{t+1} + γ V(S_{t+1}) − V(S_t) (with V of a terminal state equal to 0). If V = V_π exactly, then E[δ_t | S_t = s, A_t = a] = Q_π(s, a) − V_π(s) = A_π(s, a), so δ_t is an unbiased, one-step estimate of the advantage. If V is wrong, δ_t is biased.

### k-step advantages and GAE

Use k real rewards and then the critic:

```text
Â_t^(k) = R_{t+1} + γ R_{t+2} + ... + γ^{k−1} R_{t+k} + γ^k V(S_{t+k}) − V(S_t) = Σ_{l=0}^{k−1} γ^l δ_{t+l}
```

(The second form follows because the V terms in the sum of the δ's cancel in pairs, leaving V(S_t) and V(S_{t+k}).) Â^(1) is the TD error; as k grows to the end of the episode, Â^(k) becomes G_t − V(S_t). GAE averages all of them with geometric weights, like the λ-return of Sutton and Barto, Chapter 12:

```text
Â_t^GAE(γ, λ) = (1 − λ) ( Â_t^(1) + λ Â_t^(2) + λ² Â_t^(3) + ... )
```

Collect the coefficient of each δ. The term δ_{t+l} appears in Â^(k) for every k > l, so its total coefficient is (1 − λ) γ^l (λ^l + λ^{l+1} + ...) = γ^l λ^l. Therefore

```text
Â_t^GAE = Σ_{l=0}^{∞} (γλ)^l δ_{t+l}        and        Â_t = δ_t + γλ Â_{t+1}
```

The recursion is how it is computed, backwards from the end of the trajectory. Two special cases: λ = 0 gives δ_t (low variance, biased when V is wrong); λ = 1 gives Σ γ^l δ_{t+l} = G_t − V(S_t) (no dependence on V's accuracy beyond the baseline, high variance). Adding the critic back, Â_t + V(S_t) is the λ-return, and it is the usual regression target for the critic.

### Time limits are not terminal states

If an episode ends because the agent reached a real terminal state, the value of what follows is 0. If it is cut off by a time limit, the state is not terminal: the future reward is not zero, it is unknown. The right bootstrap is V(S_T). Treating a time-out as a terminal state biases the advantages near the limit. Our `collect` function bootstraps on truncation only.

### The actor-critic loss

With a policy network and a value network, one update minimises

```text
L = − mean( Â_t log π_θ(A_t | S_t) )  +  c_v · mean( (V_φ(S_t) − (Â_t + V_old(S_t)))² )  −  c_e · mean( entropy(π_θ(· | S_t)) )
```

The first term is the policy gradient with the advantage held constant (no gradient flows into the critic through it). The second fits the critic to the λ-return. The entropy bonus keeps the policy from becoming deterministic too early. Normalising Â to zero mean and unit variance within each batch is standard. Dividing by the batch standard deviation only rescales the gradient and removes the need to tune the learning rate to the reward scale. Subtracting the batch mean acts as one more constant baseline, which is harmless in expectation up to a small bias from estimating the mean on the same batch.

### Why PPO: reusing a batch

The policy-gradient estimator is an expectation under the policy that collected the data. After the data are collected under π_old, we can still estimate the improvement of a new policy with importance sampling, since E_{a ~ π_new}[f(a)] = E_{a ~ π_old}[r(a) f(a)] with r = π_new(a | s)/π_old(a | s):

```text
L(θ) = E_{π_old}[ r_t(θ) Â_t ]
```

At θ = θ_old the ratio is 1 and ∇L equals the policy gradient estimate (we test this). Away from θ_old the approximation degrades, and nothing in L stops the optimiser from moving far. TRPO adds a constraint on the KL divergence between old and new policy. PPO's clipped objective is a simpler way to the same end:

```text
L_clip(θ) = E[ min( r_t Â_t ,  clip(r_t, 1 − ε, 1 + ε) Â_t ) ]
```

where clip(r, a, b) limits r to [a, b], and ε is a small constant, typically between 0.1 and 0.3 (the PPO paper compared 0.1, 0.2 and 0.3 on continuous-control tasks and found 0.2 best there). Look at the two signs of the advantage:

| advantage | when r is inside [1 − ε, 1 + ε] | when r moves in the direction the advantage likes | when r moves against it |
| --- | --- | --- | --- |
| Â > 0 | gradient Â | r > 1 + ε: the term is capped at (1 + ε) Â, **gradient 0** | r < 1 − ε: the min picks r Â, gradient Â |
| Â < 0 | gradient Â | r < 1 − ε: the term is capped at (1 − ε) Â, **gradient 0** | r > 1 + ε: the min picks r Â, gradient Â |

So an action with positive advantage stops being made more likely once its probability has grown by a factor 1 + ε relative to the old policy, and an action with negative advantage stops being made less likely at 1 − ε. The min makes the objective a pessimistic bound: L_clip ≤ r Â always, and a step that makes things worse is never hidden by the clip. Two things the clip does **not** do: it does not guarantee that the new policy stays within ε (a ratio can overshoot in one minibatch step, and a shared network moves the ratios of states that are not in the minibatch), and it does not constrain the KL divergence. It only removes the incentive to go further. That is why logs usually track the fraction of clipped samples and an approximate KL, `mean(log π_old − log π_new)` over the batch, which is an unbiased estimate of KL(π_old ‖ π_new) because the samples come from π_old.

### The algorithm map beyond PPO

PPO is the default on-policy method; the other families you will meet differ in what they learn and what data they can reuse. One paragraph and the key equation each.

**SAC (soft actor-critic).** Off-policy, for continuous actions, and it maximises reward *plus policy entropy*, J = E[Σ_t r_t + α H(π(· | s_t))], so the agent prefers, among equally good behaviours, the most random one, which helps exploration and robustness. It learns two critics Q₁, Q₂ and uses the smaller one (against over-estimation, as in Double DQN), with soft target y = r + γ (1 − d) (min_i Q̄_i(s′, a′) − α log π(a′ | s′)), a′ ~ π(· | s′), and trains the policy to minimise E[α log π(a | s) − min_i Q_i(s, a)]. The temperature α is itself learned by gradient descent so that the entropy stays near a target value.

**DDPG and TD3.** For continuous actions, learn a deterministic actor a = μ_θ(s) and a critic Q_φ(s, a); the actor follows the chain rule ∇_θ J = E[∇_a Q_φ(s, a)|_{a = μ(s)} ∇_θ μ_θ(s)] (the deterministic policy gradient), exploration is noise added to the action, and target networks track the online ones by Polyak averaging θ′ ← τ θ + (1 − τ) θ′. TD3 repairs DDPG's over-estimation with three changes: *twin critics* (take the minimum), *target policy smoothing* (the target action is μ′(s′) + clip(ε, −c, c) with Gaussian ε, so the critic cannot exploit sharp peaks) and *delayed policy updates* (the actor and targets are updated once every two critic updates).

**A3C and A2C.** A3C runs many workers asynchronously, each with its own copy of the environment, computing n-step actor-critic gradients and applying them to shared parameters without waiting for the others. A2C, the synchronous version (and what this chapter implements), waits for all workers, stacks their data into one batch, and does one update: it is simpler, deterministic and makes better use of a GPU. Asynchrony turned out not to matter for the quality of the result.

**Curiosity-driven exploration (ICM, RND).** When rewards are rare, add an *intrinsic* reward for novelty, r = r_ext + β r_int. The Intrinsic Curiosity Module sets r_int = ‖φ̂(s_{t+1}) − φ(s_{t+1})‖², the error of a forward model that predicts the next state's features from φ(s_t) and a_t; the features φ are trained with an inverse model (predict a_t from φ(s_t) and φ(s_{t+1})) so that they ignore what the agent cannot influence. Random Network Distillation is simpler: r_int = ‖f_θ(s) − f̄(s)‖², where f̄ is a fixed, randomly initialised network and f_θ is trained to imitate it on the visited states; the error is large on rarely visited states and shrinks as they become familiar.

## Build it

The code is in [`src/actor_critic_ppo.py`](src/actor_critic_ppo.py) (and, for Steps 6 and 7, [`src/atari_wrappers.py`](src/atari_wrappers.py)). It contains GAE (recursion, direct definition, λ-return), tiny PyTorch actor and critic networks on a one-hot state, a rollout function, the A2C and PPO losses and a training loop. The environments are the 4 × 4 gridworld of 11.6 and the random walk of 11.4.

### Step 1: GAE by recursion, by definition and as a λ-return

Three steps of reward (0, 0, 1) ending in a terminal state, with a critic that says (0.5, 0.6, 0.8). The TD errors are (0.1, 0.2, 0.2).

```python
import numpy as np
import torch
from actor_critic_ppo import GridWorld, RandomWalk, gae, gae_direct, lambda_return, train, greedy_return

rewards = [0.0, 0.0, 1.0]
values = [0.5, 0.6, 0.8]
for lam in [0.0, 0.5, 1.0]:
    print(f"lambda={lam}: recursion", gae(rewards, values, 0.0, 1.0, lam).round(3),
          " direct", gae_direct(rewards, values, 0.0, 1.0, lam).round(3),
          " lambda-return minus V", (lambda_return(rewards, values, 0.0, 1.0, lam) - np.array(values)).round(3))
```

```text
lambda=0.0: recursion [0.1 0.2 0.2]  direct [0.1 0.2 0.2]  lambda-return minus V [0.1 0.2 0.2]
lambda=0.5: recursion [0.25 0.3  0.2 ]  direct [0.25 0.3  0.2 ]  lambda-return minus V [0.25 0.3  0.2 ]
lambda=1.0: recursion [0.5 0.4 0.2]  direct [0.5 0.4 0.2]  lambda-return minus V [0.5 0.4 0.2]
```

By hand for λ = 0.5: A_2 = 0.2; A_1 = 0.2 + 0.5 · 0.2 = 0.3; A_0 = 0.1 + 0.5 · 0.3 = 0.25. For λ = 1 the advantages are 1 − 0.5, 1 − 0.6, 1 − 0.8, the return-to-go minus the value.

### Step 2: the bias-variance dial

On the random walk of [11.4](../04-monte-carlo-and-td/README.md) the true value of the start state is exactly 0.5 (states 1 to 5 have values 1/6 to 5/6). We estimate the λ-return at the start (which is Â_0 + V(S_0)) over 20,000 episodes, first with the exact critic and then with a critic that is too high by 0.2 in every non-terminal state.

```python
env_w = RandomWalk(seed=1)
episodes = [env_w.episode() for _ in range(20000)]

def start_stats(lam, shift):
    g0 = []
    for states, rewards in episodes:
        v = RandomWalk.true_values[np.array(states) - 1] + shift
        g0.append(lambda_return(rewards, v, 0.0, 1.0, lam)[0])
    return np.mean(g0), np.std(g0)

print(f"{'lambda':>7}{'mean (exact critic)':>22}{'mean (critic + 0.2)':>22}{'std (critic + 0.2)':>21}")
for lam in [0.0, 0.5, 0.9, 0.95, 1.0]:
    m0, _ = start_stats(lam, 0.0)
    m, s = start_stats(lam, 0.2)
    print(f"{lam:>7}{m0:>22.3f}{m:>22.3f}{s:>21.3f}")
```

```text
 lambda   mean (exact critic)   mean (critic + 0.2)   std (critic + 0.2)
    0.0                 0.500                 0.700                0.167
    0.5                 0.500                 0.685                0.193
    0.9                 0.502                 0.599                0.332
   0.95                 0.502                 0.562                0.390
    1.0                 0.502                 0.502                0.500
```

With the exact critic every λ is unbiased (the column stays near 0.5; the small excess is sampling error, about 0.003 standard error). With a wrong critic the low-λ estimates inherit its error (0.7 instead of 0.5 at λ = 0) and the bias falls only slowly: it is roughly 0.2 · (1 − λ^{T−1}) for an episode of T steps, so λ = 0.5 hardly helps in a long episode. The price of lowering the bias is variance: the standard deviation grows from 0.17 to 0.50. The common default λ = 0.95 sits between the two. This is a measurement on one task, not a universal rule.

### Step 3: the clipped objective and its gradient

For the two signs of Â, with ε = 0.2, evaluate the objective and its derivative with respect to the ratio using autograd:

```python
for A in [1.0, -1.0]:
    print("A =", A)
    for r in [0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5]:
        rr = torch.tensor(r, requires_grad=True)
        out = torch.minimum(rr * A, torch.clamp(rr, 0.8, 1.2) * A)
        out.backward()
        print(f"  ratio {r:.1f}  objective {out.item():+.2f}  d/d ratio {rr.grad.item():+.1f}")
```

```text
A = 1.0
  ratio 0.5  objective +0.50  d/d ratio +1.0
  ratio 0.7  objective +0.70  d/d ratio +1.0
  ratio 0.9  objective +0.90  d/d ratio +1.0
  ratio 1.0  objective +1.00  d/d ratio +1.0
  ratio 1.1  objective +1.10  d/d ratio +1.0
  ratio 1.3  objective +1.20  d/d ratio +0.0
  ratio 1.5  objective +1.20  d/d ratio +0.0
A = -1.0
  ratio 0.5  objective -0.80  d/d ratio +0.0
  ratio 0.7  objective -0.80  d/d ratio +0.0
  ratio 0.9  objective -0.90  d/d ratio -1.0
  ratio 1.0  objective -1.00  d/d ratio -1.0
  ratio 1.1  objective -1.10  d/d ratio -1.0
  ratio 1.3  objective -1.30  d/d ratio -1.0
  ratio 1.5  objective -1.50  d/d ratio -1.0
```

For A = +1 the gradient is 0 only for r above 1.2 (and the objective is flat at +1.2). For A = −1 it is 0 only for r below 0.8. The unclipped side has gradient ±1 at every ratio, including r = 0.5 for A = +1, where the policy has made a good action less likely and is pulled back.

### Step 4: A2C and PPO on the gridworld

Each iteration collects 16 episodes. A2C takes one gradient step on that batch. PPO takes 4 epochs of minibatch steps (64 samples each) on the same batch, so it makes several times more gradient steps per sample; this is the point of PPO. The table shows the mean undiscounted return of the training episodes over windows of iterations, averaged over 3 seeds. The best possible return is −6.

```python
env = GridWorld()
windows = [(0, 5), (5, 10), (10, 20), (20, 40)]

def run(method, seeds=range(3), **kw):
    results = [train(env, method, seed=s, **kw) for s in seeds]
    curves = np.array([h["return"] for _, h in results])
    return results, curves

print(f"{'iterations':>14}" + "".join(f"{f'{a}-{b}':>9}" for a, b in windows))
for method in ["a2c", "ppo"]:
    results, curves = run(method)
    print(f"{method:>14}" + "".join(f"{curves[:, a:b].mean():>9.1f}" for a, b in windows)
          + f"   greedy return per seed: {[greedy_return(env, ac) for ac, _ in results]}")
```

```text
    iterations      0-5     5-10    10-20    20-40
           a2c    -25.2    -23.7    -19.9    -13.0   greedy return per seed: [-6.0, -6.0, -6.0]
           ppo    -19.8     -8.7     -6.3     -6.0   greedy return per seed: [-6.0, -6.0, -6.0]
```

PPO reaches near-optimal behaviour in far fewer iterations because it extracts more from each batch. A2C is not wrong, only slower per sample here (it could take a larger learning rate or more episodes per step; we did not tune it).

### Step 5: what the clip protects against

To see the clip at work we make reuse aggressive: 20 epochs per batch and a higher learning rate. We compare ε = 0.2 with ε = 10⁹, which never clips and so optimises the plain importance-sampled surrogate. The diagnostics are averaged over all 40 iterations: the fraction of samples whose ratio left [0.8, 1.2] (measured the same way in both runs) and the approximate KL. The last column is each seed's mean training return over the last 5 iterations.

```python
print(f"{'':>10}" + "".join(f"{f'{a}-{b}':>9}" for a, b in windows) + f"{'outside':>9}{'approx KL':>11}   last-5 return per seed")
for label, eps in [("eps = 0.2", 0.2), ("no clip", 1e9)]:
    results, curves = run("ppo", eps=eps, epochs=20, lr=1e-2)
    outside = np.mean([np.mean(h["clip_frac"]) for _, h in results])
    kl = np.mean([np.mean(h["kl"]) for _, h in results])
    print(f"{label:>10}" + "".join(f"{curves[:, a:b].mean():>9.1f}" for a, b in windows) + f"{outside:>9.3f}{kl:>11.3f}"
          + f"   {np.round(curves[:, -5:].mean(axis=1), 1).tolist()}")
```

```text
                0-5     5-10    10-20    20-40  outside  approx KL   last-5 return per seed
 eps = 0.2    -20.7     -8.8     -6.4     -6.2    0.254      0.062   [-6.0, -8.2, -6.0]
   no clip    -18.6     -6.3    -13.9    -13.7    0.119      0.779   [-6.0, -30.0, -6.0]
```

With the clip, every seed ends near the optimum (one seed is slower) and the average KL between consecutive policies is small. Without it, the plain surrogate rewards moving as far as the optimiser can, and the average KL per batch is about 13 times larger. One seed's policy becomes nearly deterministic early and never reaches the goal (return −30, the time limit). Once a policy is nearly deterministic the ratios and the KL are close to 0, which is why the unclipped run's "outside" fraction, averaged over all iterations, is lower than the clipped run's even though its early steps were far larger. The clip removed the incentive to move that far; it did not make the method immune, since a quarter of the samples in the clipped run still ended outside [0.8, 1.2]. Practical implementations therefore also keep the learning rate small and often stop the epochs early when the KL grows too large. These numbers come from 3 seeds on a toy task; read them as a demonstration of the mechanism, not as a benchmark.

### Step 6: Atari preprocessing as wrappers

Atari agents never see raw frames. `CatchGame` is a tiny image game with the same traps: a falling ball that is drawn only on every second frame (like a flickering sprite), three lives, and a reward of 5 for a catch. The wrappers of `src/atari_wrappers.py` each fix one problem: `MaxAndSkip` repeats each action 4 frames and takes the pixelwise maximum of the last two, `GrayResize` converts to grey and shrinks 40×40 to 20×20, `FrameStack` stacks the last 4 frames, `ClipReward` replaces the reward by its sign and `EpisodicLife` ends the learner's episode when a life is lost. The frame max first:

```python
from atari_wrappers import CatchGame, MaxAndSkip, make_env, SyncVectorEnv

def ball_visible(frame):
    return bool((frame[..., 0] == 255).any())            # the ball is the only red object

raw, skipped = CatchGame(seed=0), MaxAndSkip(CatchGame(seed=0), 4)
raw.reset(); skipped.reset()
single, pooled = [], []
for _ in range(60):
    single.append(ball_visible(raw.step(0)[0]))
    f, _, te, tr, _ = skipped.step(0)
    pooled.append(ball_visible(f))
    if te or tr:
        skipped.reset()
print(f"ball visible in a single raw frame: {np.mean(single):.2f} of the time")
print(f"ball visible after frame skip with max: {np.mean(pooled):.2f}")
```

Expected output:

```text
ball visible in a single raw frame: 0.50 of the time
ball visible after frame skip with max: 0.97
```

A single raw frame shows the ball only half the time, so an agent that looked at one frame would be blind every other step; after the skip-and-max the ball is visible in 97% of the observations. The flicker is the reason the max is over *two* frames, not one.

Now the whole stack. We play 3,000 agent steps with random actions, once with the raw game and once with the full preprocessing, and count rewards and episodes.

```python
rng = np.random.default_rng(0)

def play(env, n=3000):
    obs, _ = env.reset()
    rewards, episodes = [], 0
    for _ in range(n):
        obs, r, te, tr, _ = env.step(int(rng.integers(3)))
        rewards.append(r)
        if te or tr:
            episodes += 1
            obs, _ = env.reset()
    return obs, np.array(rewards), episodes

_, r_raw, ep_raw = play(make_env(0, clip=False, life=False, k=1))
obs, r_pre, ep_pre = play(make_env(0))
print("without clip or lives  :", sorted(set(r_raw.tolist())), "| game-over episodes:", ep_raw)
print("full preprocessing    :", sorted(set(r_pre.tolist())), "| learner episodes (one per life):", ep_pre)
print("observation            :", obs.shape, obs.dtype, f"values in [{obs.min():.1f}, {obs.max():.1f}]")
env = make_env(0)
first, _ = env.reset()
print("stack at reset: all four frames equal:", all(np.array_equal(first[0], f) for f in first))
second = env.step(0)[0]
print("after one step the oldest three frames are the previous newest three:", all(np.array_equal(second[i], first[i + 1]) for i in range(3)))
```

Expected output:

```text
without clip or lives  : [0.0, 5.0] | game-over episodes: 168
full preprocessing    : [0.0, 1.0] | learner episodes (one per life): 506
observation            : (4, 20, 20) float32 values in [0.0, 0.5]
stack at reset: all four frames equal: True
after one step the oldest three frames are the previous newest three: True
```

Clipping maps the game's reward of 5 to 1, and the episodic-life wrapper turns each lost life into the end of a learner episode: 506 episodes against 168 whole games (about three lives per game: a random policy loses all of them). The observation is a (4, 20, 20) float array with values in [0, 0.5] (the dimmest colours here), and the two stacking checks pass: at reset the first frame is repeated four times (no history yet, but a fixed shape), and each step slides the window by one frame, oldest first. The stacked frames are what let a feed-forward network see which way the ball is moving: velocity is not visible in one frame.

### Step 7: vectorized environments

Collecting data from one environment makes the policy network run once per environment step. `SyncVectorEnv` steps several environments in lock-step and resets each one automatically when it ends, so one forward pass on a batch of 8 observations chooses 8 actions at once. Here a random policy (so only the data-collection pattern matters) gathers 128 transitions each way.

```python
single = make_env(1)
obs, _ = single.reset()
calls, ended = 0, 0
for _ in range(128):
    calls += 1                                         # one policy forward pass per step
    obs, r, te, tr, _ = single.step(int(rng.integers(3)))
    if te or tr:
        ended += 1
        obs, _ = single.reset()
print(f"1 environment x 128 steps: {calls} policy calls, {ended} episodes finished, all samples come from one stream")

venv = SyncVectorEnv([lambda s=s: make_env(s) for s in range(8)])
obs = venv.reset()
calls, ended = 0, 0
for _ in range(16):
    calls += 1                                         # one batched forward pass for all 8 environments
    obs, r, te, tr = venv.step(rng.integers(0, 3, size=8))
    ended += int((te | tr).sum())
print(f"8 environments x 16 steps: {calls} policy calls, {ended} episodes finished, samples from 8 independent streams; batch shape {obs.shape}")
```

Expected output:

```text
1 environment x 128 steps: 128 policy calls, 21 episodes finished, all samples come from one stream
8 environments x 16 steps: 16 policy calls, 19 episodes finished, samples from 8 independent streams; batch shape (8, 4, 20, 20)
```

The same 128 samples cost 128 policy calls from one environment and 16 batched calls from eight. With a neural network that is 8 times fewer sequential forward passes (each pass handles a batch of 8, which is nearly free on a GPU), and the 128 samples come from eight independent games at different stages, not 128 consecutive steps of one, so a minibatch drawn from it is less correlated. PPO is on-policy: it cannot reuse old data as DQN does (Chapter 11.5), so how fast it collects fresh data decides how fast it trains, and vectorized collection is the standard answer. Boundaries need care: when an environment ends inside the batch, the stored observation is the first one of the new episode, and the advantage computation must not bootstrap across it (the `terminated` and `truncated` flags of Step 1 say how).

## Use it

PyTorch does not ship a PPO, and the reinforcement-learning libraries (Stable-Baselines3 and others) are not dependencies of this book. What PyTorch gives us is autograd, which lets us check the central identity: at the old policy, the gradient of the PPO surrogate is the policy-gradient estimate Â ∇log π.

```python
torch.manual_seed(0)
logits = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
acts = torch.randint(0, 4, (5,))
adv = torch.randn(5, dtype=torch.float64)

logp = torch.log_softmax(logits, -1)[torch.arange(5), acts]
ratio = torch.exp(logp - logp.detach())                      # exactly 1, but carries the gradient
surrogate_grad, = torch.autograd.grad((ratio * adv).mean(), logits)

probs = torch.softmax(logits, -1).detach()
manual = (adv[:, None] * (torch.nn.functional.one_hot(acts, 4) - probs)) / 5     # A (e_a - pi), averaged
print("max |autograd - manual|:", float((surrogate_grad - manual).abs().max()))
```

```text
max |autograd - manual|: 2.7755575615628914e-17
```

A real project would use a maintained library. As of 2026, Stable-Baselines3 exposes this algorithm with the same knobs we used (`clip_range` for ε, `gae_lambda` for λ, `n_epochs`, `ent_coef`, `vf_coef`); it needs the `gymnasium` package, which is not installed here.

```python
# no-run
# Optional: needs `pip install stable-baselines3 gymnasium`.
from stable_baselines3 import PPO
model = PPO("MlpPolicy", "CartPole-v1", clip_range=0.2, gae_lambda=0.95, n_epochs=10, seed=0)
model.learn(total_timesteps=50_000)
```

For Atari the same library packages Step 6 and Step 7 in two calls: `make_atari_env` applies the standard wrappers (no-op resets, frame skip with max, episodic life, fire on reset, 84×84 grey, reward clipping) and runs `n_envs` copies in a vectorized environment, and `VecFrameStack` stacks the frames; the policy is a convolutional network. It needs `ale-py` for the game ROMs, so it is not run here:

```python
# no-run
# Optional: needs `pip install "stable-baselines3[extra]" ale-py`.
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack

env = make_atari_env("PongNoFrameskip-v4", n_envs=8, seed=0)      # wrappers of Step 6, 8 copies as in Step 7
env = VecFrameStack(env, n_stack=4)                               # frame stacking, k = 4
model = PPO("CnnPolicy", env, n_steps=128, batch_size=256, n_epochs=4, clip_range=0.1, ent_coef=0.01, seed=0)
model.learn(total_timesteps=10_000_000)                           # Atari needs millions of frames
```

## Common mistakes

- **Treating a time-out as a terminal state.** Setting the bootstrap value to 0 when the episode was merely cut off biases the advantages near the limit. Distinguish `terminated` from `truncated` and bootstrap with V(S_T) on truncation.
- **Letting gradients flow through the advantage.** The advantage and the old log-probabilities are constants in the policy loss. If the critic's gradient leaks through Â, the policy loss also trains the critic in an unintended direction.
- **Reading the clip as a trust region.** The clip stops rewarding further movement; it does not stop it. Log the clip fraction and the approximate KL. A large KL with a small clip fraction means a few samples moved very far (for example, collapsing action probabilities, as in Step 5's run without the clip); check for that and consider stopping the epochs early when the KL exceeds a threshold.
- **Computing the old log-probabilities after the first update.** `logp_old` must be recorded when the data are collected, from the policy that collected them. Recomputing it from the current network makes every ratio 1 and silently turns PPO into repeated vanilla steps.
- **Comparing methods at different sample budgets or on one seed.** PPO's many gradient steps per batch are the advantage and the cost. Count environment samples as well as gradient steps, and average over seeds.
- **Normalising advantages over a tiny batch.** With one or two samples the standard deviation is meaningless; normalise over the whole batch, not per minibatch of a handful of samples.

## Summary

- An actor-critic pairs a policy (actor) with a value function (critic) and scores actions with an advantage built from the critic instead of a full return.
- GAE is Σ_l (γλ)^l δ_{t+l}, computed by Â_t = δ_t + γλ Â_{t+1}. λ = 0 is the TD error (low variance, depends on the critic); λ = 1 is G_t − V(S_t) (unbiased, noisy). Â_t + V(S_t) is the λ-return.
- Bootstrap with V(S_T) when an episode is truncated by a time limit; use 0 only at a true terminal state.
- PPO reuses a batch by maximising min(r Â, clip(r, 1 − ε, 1 + ε) Â), with r = π_new / π_old. Its gradient is zero exactly when Â > 0 and r > 1 + ε, or Â < 0 and r < 1 − ε.
- The clip removes the incentive to move far; it does not bound the KL. Monitor the clip fraction and the approximate KL.
- The same objective, with a KL penalty to a reference model, is what RLHF pipelines for language models use ([12.14](../../12-llms/14-rlhf/README.md)). GRPO ([Shao et al., 2024](#references)) keeps the clip and replaces the learned critic with a baseline computed from a group of samples for the same prompt.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518, 529-533.
- Haarnoja, T., Zhou, A., Abbeel, P., Levine, S. (2018). Soft actor-critic: off-policy maximum entropy deep reinforcement learning with a stochastic actor. *ICML 2018*. https://arxiv.org/abs/1801.01290
- Lillicrap, T. P., et al. (2016). Continuous control with deep reinforcement learning (DDPG). *ICLR 2016*. https://arxiv.org/abs/1509.02971
- Fujimoto, S., van Hoof, H., Meger, D. (2018). Addressing function approximation error in actor-critic methods (TD3). *ICML 2018*. https://arxiv.org/abs/1802.09477
- Pathak, D., Agrawal, P., Efros, A. A., Darrell, T. (2017). Curiosity-driven exploration by self-supervised prediction (ICM). *ICML 2017*. https://arxiv.org/abs/1705.05363
- Burda, Y., Edwards, H., Storkey, A., Klimov, O. (2019). Exploration by random network distillation. *ICLR 2019*. https://arxiv.org/abs/1810.12894
- Raffin, A., et al. (2021). Stable-Baselines3: reliable reinforcement learning implementations. *Journal of Machine Learning Research* 22(268). https://jmlr.org/papers/v22/20-1364.html
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 19, "Reinforcement Learning".
- Barto, A. G., Sutton, R. S., Anderson, C. W. (1983). Neuronlike adaptive elements that can solve difficult learning control problems. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-13(5), 834–846. https://doi.org/10.1109/TSMC.1983.6313077
- Mnih, V., Badia, A. P., Mirza, M., Graves, A., Lillicrap, T., Harley, T., Silver, D., Kavukcuoglu, K. (2016). Asynchronous methods for deep reinforcement learning. *ICML 2016*. https://arxiv.org/abs/1602.01783
- Schulman, J., Levine, S., Abbeel, P., Jordan, M., Moritz, P. (2015). Trust region policy optimization. *ICML 2015*. https://arxiv.org/abs/1502.05477
- Schulman, J., Moritz, P., Levine, S., Jordan, M., Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. *ICLR 2016*. https://arxiv.org/abs/1506.02438
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). Proximal policy optimization algorithms. https://arxiv.org/abs/1707.06347
- Shao, Z., et al. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models (introduces GRPO). https://arxiv.org/abs/2402.03300
- Sutton, R. S., Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press. Chapters 12 (eligibility traces, the λ-return) and 13 (actor-critic methods). http://incompleteideas.net/book/the-book-2nd.html
