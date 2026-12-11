"""Reference solutions for the chapter 11.5 exercises.

Exercise 1 (by hand). Q(s, .) = [1, 3], Q(s', .) = [2, 5], r = -1, gamma = 0.9, alpha = 0.5,
and the agent took action 1 in s. Q-learning target: -1 + 0.9 * max(2, 5) = 3.5, so
Q(s, 1) <- 3 + 0.5 * (3.5 - 3) = 3.25. SARSA with next action 0 (an exploratory move):
target -1 + 0.9 * 2 = 0.8, so Q(s, 1) <- 3 + 0.5 * (0.8 - 3) = 1.9. Q-learning ignores
what the behaviour policy will do next; SARSA does not.

Exercise 2 (written). With a fixed epsilon, the policy that Q-learning follows while learning
is epsilon-greedy with respect to the edge-hugging greedy policy, so exploration steps
fall off the cliff. Its online return is therefore worse than SARSA's, even though its
greedy policy is better. As epsilon goes to 0 the two online returns meet.

Exercise 3 (written). Double DQN: with the same noisy estimates, the max over noisy
values is biased upward (E max >= max E). Selecting with one network and evaluating with
another breaks the link between "which action looks best" and "how good it is said to be".

Exercise 4 (written). Q-learning picks 'left' from A too often because max over the ten
noisy B actions is positive on average, although each B action has mean -0.1.
"""
from __future__ import annotations

import numpy as np
import torch

from q_learning import CliffWalking, epsilon_greedy, q_learning, sarsa


def q_update(Q: np.ndarray, s: int, a: int, r: float, s2: int, done: bool, alpha: float, gamma: float,
             a2: int | None = None) -> float:
    """One tabular update in place; returns the TD error.

    a2 None: Q-learning (max over next actions). a2 given: SARSA with that next action.
    """
    if done:
        target = r
    elif a2 is None:
        target = r + gamma * Q[s2].max()
    else:
        target = r + gamma * Q[s2, a2]
    delta = target - Q[s, a]
    Q[s, a] += alpha * delta
    return float(delta)


def online_return_by_epsilon(epsilons, episodes: int = 500, seeds: int = 10) -> dict[str, list[float]]:
    """Mean reward per episode over the last 100 training episodes, averaged over seeds, on the cliff."""
    env = CliffWalking()
    out = {"q_learning": [], "sarsa": []}
    for eps in epsilons:
        for name, fn in (("q_learning", q_learning), ("sarsa", sarsa)):
            out[name].append(float(np.mean([fn(env, episodes, eps=eps, seed=s)[1][-100:].mean()
                                            for s in range(seeds)])))
    return out


def double_vs_plain_targets(q_online: np.ndarray, q_target: np.ndarray, r, done, gamma: float):
    """Plain DQN and Double DQN targets for a batch, given Q tables of shape (batch, n_actions)."""
    q_online, q_target = np.asarray(q_online, float), np.asarray(q_target, float)
    r, done = np.asarray(r, float), np.asarray(done, float)
    plain = r + gamma * (1 - done) * q_target.max(axis=1)
    pick = q_online.argmax(axis=1)
    double = r + gamma * (1 - done) * q_target[np.arange(len(r)), pick]
    return plain, double


def maximization_bias_episode_stats(method: str, episodes: int = 300, n_b_actions: int = 10,
                                    alpha: float = 0.1, eps: float = 0.1, seed: int = 0) -> float:
    """Sutton and Barto Example 6.7. Fraction of the first 300 episodes that choose 'left' in A.

    State A (0): 'right' ends with reward 0; 'left' goes to B with reward 0.
    State B (1): any of n_b_actions ends with a reward drawn from N(-0.1, 1).
    method: 'q' for Q-learning, 'double' for double Q-learning (van Hasselt 2010).
    """
    rng = np.random.default_rng(seed)
    nA = [2, n_b_actions]
    Q1 = [np.zeros(2), np.zeros(n_b_actions)]
    Q2 = [np.zeros(2), np.zeros(n_b_actions)]

    def act(s):
        q = Q1[s] + Q2[s] if method == "double" else Q1[s]
        if rng.random() < eps:
            return int(rng.integers(nA[s]))
        return int(rng.choice(np.flatnonzero(q == q.max())))

    lefts = 0
    for _ in range(episodes):
        a = act(0)
        lefts += a == 0
        if a == 1:                                   # 'right': terminate with reward 0
            continue
        b = act(1)
        r = rng.normal(-0.1, 1.0)
        if method == "q":
            Q1[1][b] += alpha * (r - Q1[1][b])
        else:
            A, B = (Q1, Q2) if rng.random() < 0.5 else (Q2, Q1)
            A[1][b] += alpha * (r - A[1][b])
        # update of Q(A, left): the target is r_A + max_b Q(B, b), r_A = 0
        if method == "q":
            Q1[0][0] += alpha * (Q1[1].max() - Q1[0][0])
        else:
            A, B = (Q1, Q2) if rng.random() < 0.5 else (Q2, Q1)
            A[0][0] += alpha * (B[1][int(A[1].argmax())] - A[0][0])
    return lefts / episodes


def dqn_loss_by_hand(q_net, target_net, batch, gamma: float) -> torch.Tensor:
    """Mean squared TD error of a batch (s, a, r, s2, done), written without calling td_targets."""
    s, a, r, s2, done = batch
    with torch.no_grad():
        y = r + gamma * (1 - done) * target_net(s2).max(dim=1).values
    q = q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
    return ((q - y) ** 2).mean()


def per_probabilities(td_errors, alpha: float, eps: float = 1e-6):
    """P(i) = p_i^alpha / sum_k p_k^alpha with p_i = |delta_i| + eps.

    alpha = 0 makes every transition equally likely (uniform replay); alpha = 1 is fully proportional."""
    p = (np.abs(np.asarray(td_errors, dtype=float)) + eps) ** alpha
    return p / p.sum()


def per_weights(probs, beta: float):
    """Importance-sampling weights (N * P(i))^(-beta), divided by their maximum.

    beta = 0 gives all ones (no correction); beta = 1 makes P(i) * w_i constant, undoing the prioritisation."""
    probs = np.asarray(probs, dtype=float)
    w = (len(probs) * probs) ** (-beta)
    return w / w.max()
