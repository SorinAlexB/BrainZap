"""Prioritized experience replay and the dueling network head (chapter 11.5)."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from dqn import linear_schedule, td_targets


class SumTree:
    """Binary tree whose leaves hold priorities and whose internal nodes hold the sums of their children.

    Updating one leaf and drawing a leaf in proportion to its priority both take O(log n) time.
    Stored in one array: node i has children 2i + 1 and 2i + 2; the leaves are the last `capacity` entries.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.size = 1
        while self.size < capacity:
            self.size *= 2
        self.tree = np.zeros(2 * self.size - 1)

    @property
    def total(self) -> float:
        return float(self.tree[0])

    def update(self, index: int, priority: float) -> None:
        node = index + self.size - 1
        delta = priority - self.tree[node]
        self.tree[node] = priority
        while node > 0:
            node = (node - 1) // 2
            self.tree[node] += delta

    def get(self, index: int) -> float:
        return float(self.tree[index + self.size - 1])

    def find(self, value: float) -> int:
        """Leaf index whose cumulative-priority interval contains `value` (0 <= value < total)."""
        node = 0
        while node < self.size - 1:
            left = 2 * node + 1
            if value < self.tree[left]:
                node = left
            else:
                value -= self.tree[left]
                node = left + 1
        return min(node - (self.size - 1), self.capacity - 1)


class PrioritizedReplay:
    """Replay buffer that samples transition i with probability p_i^alpha / sum_k p_k^alpha and returns
    importance-sampling weights w_i = (N * P(i))^(-beta) / max_j w_j.

    New transitions get the current maximum priority, so each is replayed at least once soon."""

    def __init__(self, capacity: int, obs_dim: int, alpha: float = 0.6, eps: float = 1e-3, seed: int = 0):
        self.capacity, self.alpha, self.eps = capacity, alpha, eps
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, obs_dim), np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.tree = SumTree(capacity)
        self.size = self.pos = 0
        self.max_priority = 1.0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(self, s, a, r, s2, done) -> None:
        i = self.pos
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, float(done)
        self.tree.update(i, self.max_priority ** self.alpha)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float = 0.4):
        """Stratified sampling: split [0, total) into batch_size equal segments and draw one point in each."""
        total = self.tree.total
        seg = total / batch_size
        values = (np.arange(batch_size) + self.rng.random(batch_size)) * seg
        idx = np.array([self.tree.find(min(v, total * (1 - 1e-12))) for v in values])
        prob = np.array([self.tree.get(i) for i in idx]) / total
        w = (self.size * prob) ** (-beta)
        w = w / w.max()
        batch = (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]), torch.from_numpy(self.r[idx]),
                 torch.from_numpy(self.s2[idx]), torch.from_numpy(self.done[idx]))
        return batch, idx, torch.as_tensor(w, dtype=torch.float32)

    def update_priorities(self, idx, td_errors) -> None:
        for i, e in zip(idx, np.abs(np.asarray(td_errors, dtype=float)) + self.eps):
            self.max_priority = max(self.max_priority, float(e))
            self.tree.update(int(i), float(e) ** self.alpha)


class DuelingQNet(nn.Module):
    """Shared trunk, then a state-value head V(s) and an advantage head A(s, a); Q = V + A - mean_a A.

    Subtracting the mean advantage fixes the split: V + c and A - c would give the same Q for any c, but only one
    c makes the mean of A zero, so V is the average of Q over actions and A the deviation from it."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.adv = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        a = self.adv(h)
        return self.value(h) + a - a.mean(dim=-1, keepdim=True)


def train_dqn_plus(env, total_steps: int, *, prioritized: bool = False, dueling: bool = False, gamma: float = 0.99,
                   lr: float = 2e-3, batch_size: int = 64, buffer_size: int = 50_000, learning_starts: int = 1000,
                   train_every: int = 4, target_update: int = 1000, eps_start: float = 1.0, eps_end: float = 0.05,
                   eps_duration: int = 6000, hidden: int = 128, alpha: float = 0.6, beta_start: float = 0.4,
                   seed: int = 0):
    """Double DQN with optional prioritized replay (beta annealed linearly to 1) and a dueling head.
    Returns (q_net, episode returns, steps at which episodes ended)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1)
    if dueling:
        q_net = DuelingQNet(env.obs_dim, env.n_actions, hidden)
    else:
        from dqn import mlp
        q_net = mlp(env.obs_dim, env.n_actions, hidden)
    target_net = copy.deepcopy(q_net)
    opt = torch.optim.Adam(q_net.parameters(), lr=lr)
    if prioritized:
        buffer = PrioritizedReplay(buffer_size, env.obs_dim, alpha=alpha, seed=seed + 2)
    else:
        from dqn import ReplayBuffer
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
        buffer.add(s, a, r, s2, terminated)
        s, ep_ret = s2, ep_ret + r
        if terminated or truncated:
            returns.append(ep_ret)
            ends.append(t + 1)
            s, ep_ret = env.reset(), 0.0
        if t >= learning_starts and t % train_every == 0:
            if prioritized:
                beta = beta_start + (1.0 - beta_start) * min(1.0, t / total_steps)
                (bs, ba, br, bs2, bd), idx, w = buffer.sample(batch_size, beta)
            else:
                (bs, ba, br, bs2, bd), w = buffer.sample(batch_size), torch.ones(batch_size)
            y = td_targets(target_net, br, bs2, bd, gamma, online_net=q_net)
            q = q_net(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
            loss = (w * nn.functional.smooth_l1_loss(q, y, reduction="none")).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
            opt.step()
            if prioritized:
                buffer.update_priorities(idx, (y - q).detach().numpy())
        if t % target_update == 0:
            target_net.load_state_dict(q_net.state_dict())
    return q_net, returns, ends
