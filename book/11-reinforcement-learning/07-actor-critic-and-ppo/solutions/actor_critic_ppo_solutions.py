"""Reference solutions for the chapter 11.7 exercises.

Exercise 6 (written). The game must keep running after a lost life because a life lost is a bad event inside a longer
game, and the agent should keep earning reward in the later lives; resetting the whole game at each loss would show
the agent only the first life and remove everything that happens later. Treating the loss as terminal for learning
(no bootstrapping past it) gives a sharp penalty signal; if the wrapper also ended the game, the value of a state
with one life left could never reflect the future lives.

Exercise 1 (by hand). Rewards (0, 0, 1), values (0.5, 0.6, 0.8), last value 0 (the episode ended), gamma = 1.
The TD errors are delta = (0 + 0.6 - 0.5, 0 + 0.8 - 0.6, 1 + 0 - 0.8) = (0.1, 0.2, 0.2).
With lambda = 0 the advantages are the TD errors. With lambda = 1 they are the return-to-go minus the value:
(1 - 0.5, 1 - 0.6, 1 - 0.8) = (0.5, 0.4, 0.2), which is also delta_t + delta_{t+1} + ... (0.1 + 0.2 + 0.2 = 0.5).

Exercise 2 (written). For A > 0 the objective min(r A, clip(r) A) has gradient A in r when r < 1 + eps and 0 above;
for A < 0 it has gradient A when r > 1 - eps and 0 below. Moving the ratio in the direction the advantage
already favours stops paying once the ratio leaves [1 - eps, 1 + eps]; moving it the wrong way is never clipped,
so mistakes can always be corrected.

Exercise 3 (written). When an episode is cut off by a time limit, the next state is not terminal and V(S_T) estimates
what would have followed. Setting the bootstrap value to 0 pretends the future reward is zero. With a -1 per step
task that makes the last states look better than they are.

Exercise 4 (written). The lambda-return at the start state is biased by the critic's error, and the bias shrinks as
lambda grows (at lambda = 1 it is zero). Its variance grows with lambda: lambda = 0 trusts the critic, lambda = 1
trusts the sampled rewards.

Exercise 5 (written). At pi_new = pi_old the ratio is 1, inside the clip range, so d/dtheta [ r A ] = A d/dtheta log pi.
The clipped surrogate and the policy-gradient loss then have the same gradient.
"""
from __future__ import annotations

import numpy as np
import torch

from actor_critic_ppo import RandomWalk, a2c_policy_loss, gae, lambda_return, ppo_clip_objective, ppo_policy_loss


def td_errors(rewards, values, last_value: float, gamma: float) -> np.ndarray:
    """delta_t = R_{t+1} + gamma V(S_{t+1}) - V(S_t)."""
    rewards, values = np.asarray(rewards, float), np.asarray(values, float)
    nxt = np.append(values[1:], last_value)
    return rewards + gamma * nxt - values


def gae_special_cases(rewards, values, last_value: float, gamma: float):
    """Returns (GAE with lambda=0, GAE with lambda=1, TD errors, return-to-go minus V)."""
    rewards, values = np.asarray(rewards, float), np.asarray(values, float)
    g, to_go = last_value, np.zeros(len(rewards))
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g
        to_go[t] = g
    return (gae(rewards, values, last_value, gamma, 0.0), gae(rewards, values, last_value, gamma, 1.0),
            td_errors(rewards, values, last_value, gamma), to_go - values)


def ppo_gradient_wrt_ratio(ratio: float, adv: float, eps: float) -> float:
    """d/dr min(r A, clip(r, 1-eps, 1+eps) A), by autograd."""
    r = torch.tensor(ratio, dtype=torch.float64, requires_grad=True)
    out = torch.minimum(r * adv, torch.clamp(r, 1 - eps, 1 + eps) * adv)
    out.backward()
    return float(r.grad)


def timeout_advantages(rewards, values, v_last: float, gamma: float, lam: float):
    """(correct, wrong): GAE for a trajectory cut off by a time limit, with and without bootstrapping from V(S_T)."""
    return gae(rewards, values, v_last, gamma, lam), gae(rewards, values, 0.0, gamma, lam)


def lambda_return_stats(lams, shift: float, n: int, seed: int = 0):
    """Mean and standard deviation of the lambda-return at the start state of the random walk.

    The critic is the true value plus `shift` in every non-terminal state, and 0 at the exits.
    The true value of the start state is 0.5, so mean - 0.5 is the bias.
    """
    env = RandomWalk(seed)
    episodes = [env.episode() for _ in range(n)]
    out = []
    for lam in lams:
        g0 = []
        for states, rewards in episodes:
            values = RandomWalk.true_values[np.array(states) - 1] + shift
            terminal_next = 0.0
            g0.append(lambda_return(rewards, values, terminal_next, 1.0, lam)[0])
        out.append((float(np.mean(g0)), float(np.std(g0))))
    return out


def surrogate_gradients_agree(seed: int = 0, n: int = 6, k: int = 4, eps: float = 0.2) -> float:
    """Largest absolute difference between the gradient of the PPO loss at ratio 1 and of the A2C loss."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, k, generator=g, dtype=torch.float64, requires_grad=True)
    acts = torch.randint(0, k, (n,), generator=g)
    adv = torch.randn(n, dtype=torch.float64, generator=g)
    logp = torch.log_softmax(logits, -1)[torch.arange(n), acts]
    g1, = torch.autograd.grad(a2c_policy_loss(logp, adv), logits, retain_graph=True)
    g2, = torch.autograd.grad(ppo_policy_loss(logp, logp.detach(), adv, eps), logits)
    return float((g1 - g2).abs().max())


def lives_lost_episodes(lives_sequence):
    """Learner episodes produced by an episodic-life wrapper: an episode ends whenever the life count drops, and at the
    last step. Returns (number of episodes, list of step indices, 0-based, at which they end)."""
    ends = [i for i in range(1, len(lives_sequence)) if lives_sequence[i] < lives_sequence[i - 1]]
    if not ends or ends[-1] != len(lives_sequence) - 1:
        ends.append(len(lives_sequence) - 1)
    return len(ends), ends
