"""Actor-critic, generalized advantage estimation (GAE) and PPO, chapter 11.7.

Environments follow the convention of the earlier chapters:
    reset() -> state, step(action) -> (next_state, reward, terminated, truncated)
Networks are tiny PyTorch MLPs that read a one-hot encoding of the state.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

# ---------------------------------------------------------------- environments


class GridWorld:
    """The n x n gridworld of chapter 11.6: start top-left, goal bottom-right, -1 per step.

    Actions: 0 up, 1 right, 2 down, 3 left. An episode ends at the goal (terminated) or
    after max_steps (truncated: a time limit, not a real end of the task).
    """

    n_actions = 4
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    def __init__(self, n: int = 4, max_steps: int = 30):
        self.n, self.max_steps = n, max_steps
        self.n_states = n * n
        self.goal = n * n - 1
        self.s, self.t = 0, 0

    def reset(self) -> int:
        self.s, self.t = 0, 0
        return self.s

    def step(self, action: int):
        r, c = divmod(self.s, self.n)
        dr, dc = self.moves[action]
        r, c = min(max(r + dr, 0), self.n - 1), min(max(c + dc, 0), self.n - 1)
        self.s = r * self.n + c
        self.t += 1
        terminated = self.s == self.goal
        return self.s, -1.0, terminated, (self.t >= self.max_steps) and not terminated


class RandomWalk:
    """Sutton and Barto's random walk (chapter 11.4): states 1..5, exits 0 and 6, reward 1 on the right exit."""

    true_values = np.arange(1, 6) / 6

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def episode(self) -> tuple[list[int], list[float]]:
        """States S_0..S_{T-1} visited and rewards R_1..R_T."""
        s, states, rewards = 3, [], []
        while True:
            states.append(s)
            s += 1 if self.rng.random() < 0.5 else -1
            rewards.append(1.0 if s == 6 else 0.0)
            if s in (0, 6):
                return states, rewards


# ---------------------------------------------------------------- GAE


def gae(rewards, values, last_value: float, gamma: float, lam: float) -> np.ndarray:
    """Generalized advantage estimates A_t for one trajectory, by the backward recursion.

    rewards[t] = R_{t+1}, values[t] = V(S_t), last_value = V(S_T) (0 if S_T is a true terminal state).
        delta_t = R_{t+1} + gamma V(S_{t+1}) - V(S_t)
        A_t     = delta_t + gamma lam A_{t+1}
    """
    rewards, values = np.asarray(rewards, float), np.asarray(values, float)
    T = len(rewards)
    next_values = np.append(values[1:], last_value)
    delta = rewards + gamma * next_values - values
    adv, running = np.zeros(T), 0.0
    for t in range(T - 1, -1, -1):
        running = delta[t] + gamma * lam * running
        adv[t] = running
    return adv


def gae_direct(rewards, values, last_value: float, gamma: float, lam: float) -> np.ndarray:
    """The definition: A_t = sum_{l >= 0} (gamma lam)^l delta_{t+l}, as an O(T^2) double loop."""
    rewards, values = np.asarray(rewards, float), np.asarray(values, float)
    T = len(rewards)
    v = np.append(values, last_value)
    delta = [rewards[t] + gamma * v[t + 1] - v[t] for t in range(T)]
    return np.array([sum((gamma * lam) ** l * delta[t + l] for l in range(T - t)) for t in range(T)])


def lambda_return(rewards, values, last_value: float, gamma: float, lam: float) -> np.ndarray:
    """The lambda-return G^lambda_t, by its own recursion G_t = R_{t+1} + gamma[(1 - lam) V(S_{t+1}) + lam G_{t+1}].

    The last step bootstraps: G_{T-1} = R_T + gamma V(S_T). Then A_t = G^lambda_t - V(S_t).
    """
    rewards, values = np.asarray(rewards, float), np.asarray(values, float)
    T = len(rewards)
    g, out = 0.0, np.zeros(T)
    for t in range(T - 1, -1, -1):
        nxt_v = last_value if t == T - 1 else values[t + 1]
        nxt_g = last_value if t == T - 1 else g
        g = rewards[t] + gamma * ((1 - lam) * nxt_v + lam * nxt_g)
        out[t] = g
    return out


# ---------------------------------------------------------------- networks and rollouts


def one_hot(states, n: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(torch.as_tensor(states, dtype=torch.long), n).float()


def make_net(n_in: int, n_out: int, hidden: int = 32) -> nn.Module:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, n_out))


class ActorCritic(nn.Module):
    """Two small separate networks: logits of pi(. | s) and the state value V(s)."""

    def __init__(self, n_states: int, n_actions: int, hidden: int = 32):
        super().__init__()
        self.n_states = n_states
        self.pi = make_net(n_states, n_actions, hidden)
        self.v = make_net(n_states, 1, hidden)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Categorical:
        return torch.distributions.Categorical(logits=self.pi(obs))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v(obs).squeeze(-1)


@torch.no_grad()
def collect(env, ac: ActorCritic, n_episodes: int, gamma: float, lam: float, gen: torch.Generator):
    """Run whole episodes with the current policy and compute GAE advantages and value targets.

    At a true terminal state the bootstrap value is 0. When the episode is cut off by the time limit
    the state is not terminal, so we bootstrap with V(S_T). Returns a dict of tensors plus the
    undiscounted return of every episode.
    """
    obs, acts, logps, advs, rets, totals = [], [], [], [], [], []
    for _ in range(n_episodes):
        s, S, A, L, R = env.reset(), [], [], [], []
        while True:
            o = one_hot([s], ac.n_states)
            d = ac.dist(o)
            a = torch.multinomial(d.probs, 1, generator=gen)[0]
            s2, r, terminated, truncated = env.step(int(a))
            S.append(s), A.append(int(a)), L.append(float(d.log_prob(a))), R.append(r)
            s = s2
            if terminated or truncated:
                break
        values = ac.value(one_hot(S, ac.n_states)).numpy()
        last = 0.0 if terminated else float(ac.value(one_hot([s], ac.n_states)))
        adv = gae(R, values, last, gamma, lam)
        obs.append(S), acts.append(A), logps.append(L), advs.append(adv), rets.append(adv + values)
        totals.append(sum(R))
    cat = lambda xs, dt: torch.tensor(np.concatenate(xs), dtype=dt)
    batch = {"obs": one_hot(np.concatenate(obs), ac.n_states), "act": cat(acts, torch.long),
             "logp": cat(logps, torch.float32), "adv": cat(advs, torch.float32), "ret": cat(rets, torch.float32)}
    return batch, totals


# ---------------------------------------------------------------- losses


def a2c_policy_loss(logp: torch.Tensor, adv: torch.Tensor) -> torch.Tensor:
    """Vanilla actor-critic policy loss: minus the mean of A_t log pi(A_t | S_t), advantage held constant."""
    return -(adv.detach() * logp).mean()


def ppo_clip_objective(logp_new: torch.Tensor, logp_old: torch.Tensor, adv: torch.Tensor, eps: float) -> torch.Tensor:
    """Per-sample PPO clipped surrogate L = min(r A, clip(r, 1 - eps, 1 + eps) A), with r = pi_new / pi_old."""
    ratio = torch.exp(logp_new - logp_old)
    return torch.minimum(ratio * adv, torch.clamp(ratio, 1 - eps, 1 + eps) * adv)


def ppo_policy_loss(logp_new, logp_old, adv, eps: float) -> torch.Tensor:
    """Minus the mean clipped surrogate (we minimise)."""
    return -ppo_clip_objective(logp_new, logp_old.detach(), adv.detach(), eps).mean()


# ---------------------------------------------------------------- training


def train(env, method: str = "ppo", iterations: int = 40, episodes: int = 16, epochs: int = 4, minibatch: int = 64,
          eps: float = 0.2, gamma: float = 0.99, lam: float = 0.95, lr: float = 3e-3, vf_coef: float = 0.5,
          ent_coef: float = 0.01, seed: int = 0, hidden: int = 32, diag_eps: float = 0.2):
    """Train an actor-critic on `env`.

    method 'a2c': one gradient step per batch of episodes. method 'ppo': `epochs` passes over the same batch
    in shuffled minibatches, with the clipped surrogate. Advantages are normalised within the batch.
    Returns (ac, history) where history has the mean undiscounted return, the fraction of clipped samples
    and the mean approximate KL (old || new) for every iteration. The clip fraction always uses
    the reference width `diag_eps` (not `eps`), so runs with different eps can be compared.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    ac = ActorCritic(env.n_states, env.n_actions, hidden)
    opt = torch.optim.Adam(ac.parameters(), lr=lr)
    hist = {"return": [], "clip_frac": [], "kl": []}
    for _ in range(iterations):
        batch, totals = collect(env, ac, episodes, gamma, lam, gen)
        adv = batch["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(adv)
        n_epochs = 1 if method == "a2c" else epochs
        clipped, kls, count = 0.0, 0.0, 0
        for _e in range(n_epochs):
            idx = torch.randperm(n, generator=gen) if method == "ppo" else torch.arange(n)
            for start in range(0, n, minibatch if method == "ppo" else n):
                mb = idx[start:start + (minibatch if method == "ppo" else n)]
                d = ac.dist(batch["obs"][mb])
                logp = d.log_prob(batch["act"][mb])
                if method == "a2c":
                    pol = a2c_policy_loss(logp, adv[mb])
                else:
                    pol = ppo_policy_loss(logp, batch["logp"][mb], adv[mb], eps)
                    ratio = torch.exp(logp - batch["logp"][mb]).detach()
                    clipped += float(((ratio - 1).abs() > diag_eps).float().sum())
                    kls += float((batch["logp"][mb] - logp).detach().sum())
                    count += len(mb)
                vloss = ((ac.value(batch["obs"][mb]) - batch["ret"][mb]) ** 2).mean()
                loss = pol + vf_coef * vloss - ent_coef * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        hist["return"].append(float(np.mean(totals)))
        hist["clip_frac"].append(clipped / count if count else 0.0)
        hist["kl"].append(kls / count if count else 0.0)
    return ac, hist


def greedy_return(env, ac: ActorCritic) -> float:
    """Undiscounted return of the greedy (argmax) policy for one episode."""
    s, total = env.reset(), 0.0
    while True:
        with torch.no_grad():
            a = int(ac.pi(one_hot([s], ac.n_states)).argmax())
        s, r, terminated, truncated = env.step(a)
        total += r
        if terminated or truncated:
            return total
