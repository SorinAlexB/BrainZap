"""Deep Q-networks (Mnih et al. 2015) at small scale, chapter 11.5."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


class ReplayBuffer:
    """Fixed-size ring buffer of transitions (s, a, r, s2, done); uniform random minibatches."""

    def __init__(self, capacity: int, obs_dim: int, seed: int = 0):
        self.capacity = capacity
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, obs_dim), np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.size = 0
        self.pos = 0
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, s2, done) -> None:
        i = self.pos
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, float(done)
        self.pos = (self.pos + 1) % self.capacity      # overwrite the oldest when full
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        return self.size

    def sample(self, batch_size: int):
        idx = self.rng.integers(self.size, size=batch_size)
        return (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]), torch.from_numpy(self.r[idx]),
                torch.from_numpy(self.s2[idx]), torch.from_numpy(self.done[idx]))


def mlp(obs_dim: int, n_actions: int, hidden: int = 64) -> nn.Module:
    return nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_actions))


def td_targets(target_net: nn.Module, r, s2, done, gamma: float, online_net: nn.Module | None = None):
    """y = r + gamma (1 - done) max_a Q_target(s2, a).

    With online_net given, use Double DQN: the online net picks the action and
    the target net evaluates it (van Hasselt et al. 2016).
    """
    with torch.no_grad():
        q_next = target_net(s2)
        if online_net is None:
            best = q_next.max(dim=1).values
        else:
            a_star = online_net(s2).argmax(dim=1, keepdim=True)
            best = q_next.gather(1, a_star).squeeze(1)
        return r + gamma * (1.0 - done) * best


def linear_schedule(start: float, end: float, duration: int, t: int) -> float:
    return end + (start - end) * max(0.0, 1.0 - t / duration)


def train_dqn(env, total_steps: int, *, gamma: float = 0.99, lr: float = 1e-3, batch_size: int = 64,
              buffer_size: int = 50_000, learning_starts: int = 1000, train_every: int = 1,
              target_update: int = 500, eps_start: float = 1.0, eps_end: float = 0.05,
              eps_duration: int = 10_000, hidden: int = 64, double: bool = False,
              use_target: bool = True, seed: int = 0):
    """Train a DQN agent. Returns (q_net, list of episode returns, list of the steps at which they ended).

    env must provide reset(seed) -> obs, step(a) -> (obs, r, terminated, truncated),
    and attributes obs_dim, n_actions.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1)
    q_net = mlp(env.obs_dim, env.n_actions, hidden)
    target_net = copy.deepcopy(q_net) if use_target else q_net
    opt = torch.optim.Adam(q_net.parameters(), lr=lr)
    buffer = ReplayBuffer(buffer_size, env.obs_dim, seed=seed + 2)
    returns, ends = [], []
    s, ep_ret = env.reset(seed=seed), 0.0
    for t in range(total_steps):
        eps = linear_schedule(eps_start, eps_end, eps_duration, t)
        if rng.random() < eps:
            a = int(rng.integers(env.n_actions))
        else:
            with torch.no_grad():
                a = int(q_net(torch.from_numpy(s)).argmax())
        s2, r, terminated, truncated = env.step(a)
        # store `terminated` only: a time-limit cut is not a real end, so we still bootstrap there
        buffer.add(s, a, r, s2, terminated)
        s, ep_ret = s2, ep_ret + r
        if terminated or truncated:
            returns.append(ep_ret)
            ends.append(t + 1)
            s, ep_ret = env.reset(), 0.0
        if t >= learning_starts and t % train_every == 0:
            bs, ba, br, bs2, bd = buffer.sample(batch_size)
            y = td_targets(target_net, br, bs2, bd, gamma, online_net=q_net if double else None)
            q = q_net(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
            loss = nn.functional.smooth_l1_loss(q, y)       # Huber loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
            opt.step()
        if use_target and t % target_update == 0:
            target_net.load_state_dict(q_net.state_dict())
    return q_net, returns, ends


def evaluate_policy(env, q_net: nn.Module, episodes: int, seed: int = 100) -> list[float]:
    """Greedy returns over a few episodes (no exploration)."""
    out = []
    for e in range(episodes):
        s, total, done = env.reset(seed=seed + e), 0.0, False
        while not done:
            with torch.no_grad():
                a = int(q_net(torch.from_numpy(s)).argmax())
            s, r, terminated, truncated = env.step(a)
            total += r
            done = terminated or truncated
        out.append(total)
    return out
