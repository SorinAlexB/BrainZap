"""Offline reinforcement learning, chapter 11.9.

A small deterministic gridworld, logged datasets from different behaviour policies, behaviour cloning, fitted Q
iteration (FQI) and its conservative variant (a CQL-style penalty, Kumar et al. 2020), all with tiny PyTorch networks.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

# ------------------------------------------------------------ environment


class OfflineGrid:
    """n x n deterministic gridworld: goal in the bottom-right corner, reward -1 per step, time limit max_steps.

    Actions: 0 up, 1 right, 2 down, 3 left (walls leave the agent in place). `done` means a real terminal state
    (the goal); the time limit is a truncation and is not a terminal state.
    """

    n_actions = 4
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    def __init__(self, n: int = 5, max_steps: int = 30):
        self.n, self.max_steps = n, max_steps
        self.n_states = n * n
        self.goal = n * n - 1
        self.s, self.t = 0, 0

    def features(self, states) -> torch.Tensor:
        """(row, col) scaled to [0, 1] and one-hot of the cell concatenated: shape (N, 2 + n_states)."""
        states = torch.as_tensor(states, dtype=torch.long)
        rc = torch.stack([states // self.n, states % self.n], dim=1).float() / (self.n - 1)
        return torch.cat([rc, torch.nn.functional.one_hot(states, self.n_states).float()], dim=1)

    @property
    def obs_dim(self) -> int:
        return 2 + self.n_states

    def move(self, s: int, a: int) -> int:
        r, c = divmod(s, self.n)
        dr, dc = self.moves[a]
        return min(max(r + dr, 0), self.n - 1) * self.n + min(max(c + dc, 0), self.n - 1)

    def reset(self, s: int = 0) -> int:
        self.s, self.t = s, 0
        return s

    def step(self, a: int):
        self.s = self.move(self.s, a)
        self.t += 1
        done = self.s == self.goal
        return self.s, -1.0, done, self.t >= self.max_steps and not done


def optimal_q(env: OfflineGrid, gamma: float) -> np.ndarray:
    """Q* of the deterministic grid by value iteration (the goal has value 0)."""
    Q = np.zeros((env.n_states, 4))
    for _ in range(200):
        V = Q.max(axis=1)
        V[env.goal] = 0.0
        for s in range(env.n_states):
            if s == env.goal:
                continue
            for a in range(4):
                Q[s, a] = -1.0 + gamma * V[env.move(s, a)]
    Q[env.goal] = 0.0
    return Q


# ------------------------------------------------------------ logged data


def expert_policy(Q_star: np.ndarray, eps: float):
    """Optimal action (ties broken uniformly) with probability 1 - eps, otherwise uniform over the four actions."""
    def act(s: int, rng) -> int:
        if rng.random() < eps:
            return int(rng.integers(4))
        return int(rng.choice(np.flatnonzero(np.isclose(Q_star[s], Q_star[s].max()))))
    return act


def uniform_policy(allowed=(0, 1, 2, 3)):
    """Uniform over the allowed actions. allowed=(1, 2) is the 'narrow' behaviour: only right and down."""
    allowed = list(allowed)

    def act(s: int, rng) -> int:
        return int(rng.choice(allowed))
    return act


def collect_dataset(env: OfflineGrid, policy, n_episodes: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Run `policy(s, rng)` from the top-left corner and log (s, a, r, s', done) for every step."""
    rng = np.random.default_rng(seed)
    S, A, R, S2, D = [], [], [], [], []
    for _ in range(n_episodes):
        s = env.reset(0)
        while True:
            a = policy(s, rng)
            s2, r, done, trunc = env.step(a)
            S.append(s), A.append(a), R.append(r), S2.append(s2), D.append(done)
            s = s2
            if done or trunc:
                break
    return {"s": np.array(S), "a": np.array(A), "r": np.array(R, dtype=np.float32), "s2": np.array(S2),
            "done": np.array(D, dtype=np.float32)}


def coverage(data: dict[str, np.ndarray], n_states: int = 25, n_actions: int = 4) -> np.ndarray:
    """Count matrix N(s, a) of the dataset."""
    N = np.zeros((n_states, n_actions), dtype=int)
    np.add.at(N, (data["s"], data["a"]), 1)
    return N


# ------------------------------------------------------------ evaluation


def greedy_returns(env: OfflineGrid, act) -> np.ndarray:
    """Return of the deterministic policy `act(s) -> a` started from every non-goal cell (the time limit applies)."""
    out = []
    for s0 in range(env.n_states):
        if s0 == env.goal:
            continue
        s, total = env.reset(s0), 0.0
        while True:
            s, r, done, trunc = env.step(act(s))
            total += r
            if done or trunc:
                break
        out.append(total)
    return np.array(out)


def net_policy(env: OfflineGrid, net: nn.Module):
    """Greedy action of a network that maps features to 4 scores (Q-values or logits)."""
    with torch.no_grad():
        table = net(env.features(np.arange(env.n_states))).argmax(dim=1).numpy()
    return lambda s: int(table[s])


# ------------------------------------------------------------ learners


def make_net(env: OfflineGrid, hidden: int = 64) -> nn.Module:
    return nn.Sequential(nn.Linear(env.obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, env.n_actions))


def behaviour_cloning(env: OfflineGrid, data, steps: int = 500, lr: float = 3e-3, seed: int = 0) -> nn.Module:
    """Supervised learning of the logged action from the state (cross-entropy). Rewards are ignored."""
    torch.manual_seed(seed)
    net = make_net(env)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    x, a = env.features(data["s"]), torch.as_tensor(data["a"], dtype=torch.long)
    for _ in range(steps):
        loss = nn.functional.cross_entropy(net(x), a)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def cql_penalty(q_all: torch.Tensor, a_data: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of logsumexp_a Q(s, a) - Q(s, a_data): the CQL(H) regulariser for discrete actions."""
    return (torch.logsumexp(q_all, dim=1) - q_all.gather(1, a_data[:, None]).squeeze(1)).mean()


def fitted_q_iteration(env: OfflineGrid, data, gamma: float = 0.95, iterations: int = 25, inner_steps: int = 60,
                       lr: float = 3e-3, cql_alpha: float = 0.0, seed: int = 0) -> nn.Module:
    """Fitted Q iteration (Ernst et al. 2005) with a neural Q-network, with an optional CQL penalty.

    Round k: freeze the current network as the target, build y = r + gamma (1 - done) max_a' Q_k(s', a'), and take
    `inner_steps` full-batch Adam steps on  mean (Q(s, a) - y)^2 + cql_alpha * penalty.
    """
    torch.manual_seed(seed)
    net = make_net(env)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    x, x2 = env.features(data["s"]), env.features(data["s2"])
    a = torch.as_tensor(data["a"], dtype=torch.long)
    r, d = torch.as_tensor(data["r"]), torch.as_tensor(data["done"])
    for _ in range(iterations):
        with torch.no_grad():
            y = r + gamma * (1 - d) * net(x2).max(dim=1).values
        for _ in range(inner_steps):
            q_all = net(x)
            loss = ((q_all.gather(1, a[:, None]).squeeze(1) - y) ** 2).mean()
            if cql_alpha > 0:
                loss = loss + cql_alpha * cql_penalty(q_all, a)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def q_table(env: OfflineGrid, net: nn.Module) -> np.ndarray:
    with torch.no_grad():
        return net(env.features(np.arange(env.n_states))).numpy()


def overestimation_report(env: OfflineGrid, net: nn.Module, data, Q_star: np.ndarray) -> dict[str, float]:
    """Q-network minus Q*, split into pairs that appear in the data and pairs that do not (non-goal states only)."""
    Q = q_table(env, net)
    seen = coverage(data, env.n_states, env.n_actions) > 0
    live = np.arange(env.n_states) != env.goal
    gap = Q - Q_star
    return {"mean gap, pairs in data": float(gap[live][seen[live]].mean()),
            "mean gap, pairs not in data": float(gap[live][~seen[live]].mean()) if (~seen[live]).any() else float("nan")}


# ------------------------------------------------------------ closed-form pieces used in the text


def bc_compounding_cost(eps: float, horizon: int) -> float:
    """Expected number of 'off-expert' steps when each step independently goes wrong with probability eps and the
    agent is then lost for the rest of the episode: sum_{t=1}^{T} (1 - (1 - eps)^t)."""
    t = np.arange(1, horizon + 1)
    return float((1 - (1 - eps) ** t).sum())


def cql_tabular_target(bellman: np.ndarray, mu: np.ndarray, pi_beta: np.ndarray, alpha: float) -> np.ndarray:
    """The minimiser of  alpha (sum_a mu_a Q_a - sum_a pi_beta_a Q_a) + 1/2 sum_a pi_beta_a (Q_a - bellman_a)^2
    for one state: Q_a = bellman_a - alpha (mu_a / pi_beta_a - 1). Requires pi_beta_a > 0 wherever it is used."""
    return bellman - alpha * (mu / pi_beta - 1.0)


def sampled_returns(env: OfflineGrid, net: nn.Module, repeats: int = 20, seed: int = 0) -> float:
    """Mean return of the stochastic policy softmax(net(s)) started from every non-goal cell, `repeats` episodes each."""
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        probs = torch.softmax(net(env.features(np.arange(env.n_states))), dim=1).numpy()
    total, count = 0.0, 0
    for s0 in range(env.n_states):
        if s0 == env.goal:
            continue
        for _ in range(repeats):
            s, ret = env.reset(s0), 0.0
            while True:
                s, r, done, trunc = env.step(int(rng.choice(4, p=probs[s])))
                ret += r
                if done or trunc:
                    break
            total, count = total + ret, count + 1
    return total / count
