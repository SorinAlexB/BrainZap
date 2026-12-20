"""n-step TD, eligibility traces and linear function approximation, following Sutton and Barto: the
19-state random walk, the lambda-return and TD(lambda), state aggregation on a 1,000-state walk with
gradient Monte Carlo and semi-gradient TD, tile coding with SARSA(lambda) on Mountain Car, and Baird's
counterexample, where off-policy semi-gradient TD diverges and TDC does not. Chapter 11.10."""
from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------- 19-state random walk
def random_walk_episode(rng, n_states: int = 19):
    """States 1..n, start in the middle, step left or right with equal probability; reward -1 on the left
    exit, +1 on the right exit, 0 otherwise. Returns lists of states and rewards (reward i follows state i)."""
    s = (n_states + 1) // 2
    states, rewards = [s], []
    while True:
        s += 1 if rng.random() < 0.5 else -1
        if s == 0:
            rewards.append(-1.0)
            return states, rewards
        if s == n_states + 1:
            rewards.append(1.0)
            return states, rewards
        rewards.append(0.0)
        states.append(s)


def true_values_walk(n_states: int = 19) -> np.ndarray:
    """v(s) for s = 1..n: linear from -1 to 1 (index 0 and n+1 are terminal, value 0)."""
    v = np.zeros(n_states + 2)
    v[1:-1] = np.linspace(-1, 1, n_states + 2)[1:-1]
    return v


def n_step_td(n: int, alpha: float, episodes: int = 10, gamma: float = 1.0, seed: int = 0, n_states: int = 19):
    """Online n-step TD prediction. Returns the RMS error over non-terminal states, averaged over episodes."""
    rng = np.random.default_rng(seed)
    V = np.zeros(n_states + 2)
    true = true_values_walk(n_states)
    errs = []
    for _ in range(episodes):
        states, rewards = random_walk_episode(rng, n_states)
        T = len(rewards)
        for tau in range(T):
            G = sum(gamma ** (i - tau) * rewards[i] for i in range(tau, min(tau + n, T)))
            if tau + n < T:
                G += gamma ** n * V[states[tau + n]]
            s = states[tau]
            V[s] += alpha * (G - V[s])
        errs.append(np.sqrt(np.mean((V[1:-1] - true[1:-1]) ** 2)))
    return float(np.mean(errs)), V


def lambda_returns(states, rewards, V, lam: float, gamma: float = 1.0) -> np.ndarray:
    """The lambda-return for every time step of an episode, from the n-step returns with weights
    (1 - lam) lam^(n-1), and lam^(T-t-1) on the full return."""
    T = len(rewards)
    G_lam = np.zeros(T)
    for t in range(T):
        total, weight = 0.0, 0.0
        for n in range(1, T - t):
            Gn = sum(gamma ** (i - t) * rewards[i] for i in range(t, t + n)) + gamma ** n * V[states[t + n]]
            w = (1 - lam) * lam ** (n - 1)
            total += w * Gn
            weight += w
        Gfull = sum(gamma ** (i - t) * rewards[i] for i in range(t, T))
        total += (1 - weight) * Gfull
        G_lam[t] = total
    return G_lam


def offline_lambda_return_update(states, rewards, V, lam, alpha, gamma=1.0) -> np.ndarray:
    """Forward view: at the end of the episode, move each visited state toward its lambda-return."""
    G = lambda_returns(states, rewards, V, lam, gamma)
    dV = np.zeros_like(V)
    for t, s in enumerate(states):
        dV[s] += alpha * (G[t] - V[s])
    return V + dV


def offline_td_lambda_update(states, rewards, V, lam, alpha, gamma=1.0) -> np.ndarray:
    """Backward view with accumulating traces, increments summed and applied at the end of the episode.
    Equal to the offline lambda-return update (Sutton and Barto, section 12.2)."""
    z = np.zeros_like(V)
    dV = np.zeros_like(V)
    T = len(rewards)
    for t in range(T):
        s = states[t]
        v_next = V[states[t + 1]] if t + 1 < T else 0.0
        delta = rewards[t] + gamma * v_next - V[s]
        z *= gamma * lam
        z[s] += 1
        dV += alpha * delta * z
    return V + dV


def td_lambda(lam: float, alpha: float, episodes: int = 10, gamma: float = 1.0, seed: int = 0, n_states: int = 19,
              trace: str = "accumulating"):
    """Online TD(lambda) prediction with accumulating or replacing traces; RMS error averaged over episodes."""
    rng = np.random.default_rng(seed)
    V = np.zeros(n_states + 2)
    true = true_values_walk(n_states)
    errs = []
    for _ in range(episodes):
        states, rewards = random_walk_episode(rng, n_states)
        z = np.zeros_like(V)
        for t in range(len(rewards)):
            s = states[t]
            v_next = V[states[t + 1]] if t + 1 < len(rewards) else 0.0
            delta = rewards[t] + gamma * v_next - V[s]
            z *= gamma * lam
            z[s] = 1.0 if trace == "replacing" else z[s] + 1.0
            V += alpha * delta * z
        errs.append(np.sqrt(np.mean((V[1:-1] - true[1:-1]) ** 2)))
    return float(np.mean(errs)), V


# ---------------------------------------------------------------- 1,000-state walk with state aggregation
def big_walk_episode(rng, n: int = 1000, jump: int = 100):
    """States 1..n, start at n/2, jump uniformly 1..jump steps left or right; past the left edge: reward -1,
    past the right edge: +1."""
    s = n // 2
    states = [s]
    while True:
        step = int(rng.integers(1, jump + 1)) * (1 if rng.random() < 0.5 else -1)
        s += step
        if s < 1:
            return states, -1.0
        if s > n:
            return states, 1.0
        states.append(s)


def big_walk_true_values(n: int = 1000, jump: int = 100, tol: float = 1e-9) -> np.ndarray:
    """v(s) for s = 1..n (index 0 unused) by iterative policy evaluation. Jumps past an edge land on that
    edge's terminal value, so pad the value array with jump copies of -1 and +1 and average windows."""
    V = np.zeros(n)
    while True:
        padded = np.r_[-np.ones(jump), V, np.ones(jump)]
        c = np.r_[0.0, np.cumsum(padded)]
        i = np.arange(n) + jump                     # position of state s in `padded`
        left = c[i] - c[i - jump]                   # states s-jump .. s-1
        right = c[i + jump + 1] - c[i + 1]          # states s+1 .. s+jump
        new = (left + right) / (2 * jump)
        if np.max(np.abs(new - V)) < tol:
            return np.r_[0.0, new]
        V = new


def aggregate_features(s: int, n: int = 1000, groups: int = 10) -> int:
    return (s - 1) * groups // n


def gradient_mc_aggregation(episodes: int, alpha: float = 2e-5, n: int = 1000, groups: int = 10, seed: int = 0):
    """Gradient Monte Carlo with state aggregation (one weight per group of states)."""
    rng = np.random.default_rng(seed)
    w = np.zeros(groups)
    for _ in range(episodes):
        states, G = big_walk_episode(rng, n)
        for s in states:
            g = aggregate_features(s, n, groups)
            w[g] += alpha * (G - w[g])
    return w


def semi_gradient_td_aggregation(episodes: int, alpha: float = 2e-4, n: int = 1000, groups: int = 10, seed: int = 0):
    """Semi-gradient TD(0) with state aggregation."""
    rng = np.random.default_rng(seed)
    w = np.zeros(groups)
    for _ in range(episodes):
        states, G = big_walk_episode(rng, n)
        for i, s in enumerate(states):
            g = aggregate_features(s, n, groups)
            if i + 1 < len(states):
                target = w[aggregate_features(states[i + 1], n, groups)]
                r = 0.0
            else:
                target, r = 0.0, G
            w[g] += alpha * (r + target - w[g])
    return w


def state_distribution(episodes: int = 2000, n: int = 1000, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mu = np.zeros(n + 1)
    for _ in range(episodes):
        for s in big_walk_episode(rng, n)[0]:
            mu[s] += 1
    return mu / mu.sum()


def ve(w, true, mu, n: int = 1000, groups: int = 10) -> float:
    """The mean squared value error weighted by the on-policy state distribution, square-rooted."""
    est = np.array([w[aggregate_features(s, n, groups)] for s in range(1, n + 1)])
    return float(np.sqrt(np.sum(mu[1:] * (est - true[1:]) ** 2)))


# ---------------------------------------------------------------- Mountain Car with tile coding
class MountainCar:
    """Sutton and Barto, example 10.1: position in [-1.2, 0.5], velocity in [-0.07, 0.07], actions
    reverse/zero/forward, reward -1 per step until the car passes position 0.5."""

    def reset(self, rng):
        self.x, self.v = rng.uniform(-0.6, -0.4), 0.0
        return self.x, self.v

    def step(self, a: int):
        self.v = min(max(self.v + 0.001 * (a - 1) - 0.0025 * math.cos(3 * self.x), -0.07), 0.07)
        self.x += self.v
        if self.x < -1.2:
            self.x, self.v = -1.2, 0.0
        done = self.x >= 0.5
        return (self.x, self.v), -1.0, done


class TileCoder:
    """Grid tilings over (position, velocity), each offset by an asymmetric fraction of a tile, with
    per-action weights. Returns the active tile indices for a state and action."""

    def __init__(self, tilings: int = 8, tiles: int = 8, n_actions: int = 3):
        self.tilings, self.tiles, self.n_actions = tilings, tiles, n_actions
        self.per_tiling = (tiles + 1) ** 2
        self.size = tilings * self.per_tiling * n_actions

    def active(self, x: float, v: float, a: int) -> np.ndarray:
        xs = (x + 1.2) / 1.7 * self.tiles
        vs = (v + 0.07) / 0.14 * self.tiles
        idx = np.empty(self.tilings, dtype=np.int64)
        for t in range(self.tilings):
            ix = int(xs + t / self.tilings)
            iv = int(vs + (3 * t % self.tilings) / self.tilings)
            idx[t] = ((a * self.tilings + t) * self.per_tiling) + ix * (self.tiles + 1) + iv
        return idx


def sarsa_lambda_mountain_car(episodes: int = 50, lam: float = 0.9, alpha: float = 0.5, tilings: int = 8,
                              max_steps: int = 5000, seed: int = 0) -> list[int]:
    """Semi-gradient SARSA(lambda) with replacing traces, tile coding and optimistic zero initial values
    (rewards are -1, so untried actions look good). alpha is divided by the number of tilings. Returns the
    number of steps per episode."""
    rng = np.random.default_rng(seed)
    tc = TileCoder(tilings)
    w = np.zeros(tc.size)
    env = MountainCar()
    a_step = alpha / tilings
    lengths = []

    def q(x, v, a):
        return w[tc.active(x, v, a)].sum()

    def greedy(x, v):
        vals = [q(x, v, a) for a in range(3)]
        best = max(vals)
        return int(rng.choice([a for a in range(3) if vals[a] == best]))

    for _ in range(episodes):
        x, v = env.reset(rng)
        a = greedy(x, v)
        z = np.zeros_like(w)
        for step in range(1, max_steps + 1):
            feats = tc.active(x, v, a)
            (x2, v2), r, done = env.step(a)
            delta = r - w[feats].sum()
            z *= lam
            z[feats] = 1.0
            if done:
                w += a_step * delta * z
                break
            a2 = greedy(x2, v2)
            delta += w[tc.active(x2, v2, a2)].sum()
            w += a_step * delta * z
            x, v, a = x2, v2, a2
        lengths.append(step)
    return lengths


# ---------------------------------------------------------------- Baird's counterexample
def baird_features() -> np.ndarray:
    """Seven states, eight weights: upper states i = 0..5 have value 2 w_i + w_7, the lower state 6 has
    w_6 + 2 w_7 (Sutton and Barto, figure 11.1)."""
    X = np.zeros((7, 8))
    for i in range(6):
        X[i, i] = 2
        X[i, 7] = 1
    X[6, 6] = 1
    X[6, 7] = 2
    return X


def baird(method: str = "semi_gradient_td", steps: int = 1000, alpha: float = 0.01, beta: float = 0.005,
          gamma: float = 0.99, seed: int = 0) -> np.ndarray:
    """Off-policy prediction on Baird's counterexample. The behaviour policy takes 'dashed' (to a random
    upper state) with probability 6/7 and 'solid' (to the lower state) with 1/7; the target policy always
    takes 'solid'. All rewards are zero, so the true values are zero. Returns the RMS of the estimated values
    over the seven states at every step (the error, since the truth is zero).
    'semi_gradient_td' is off-policy semi-gradient TD(0) with importance sampling; 'tdc' is gradient-TD
    (TD with gradient correction), which converges."""
    rng = np.random.default_rng(seed)
    X = baird_features()
    w = np.array([1, 1, 1, 1, 1, 1, 10, 1], dtype=float)
    h = np.zeros(8)
    s = int(rng.integers(7))
    norms = []
    for _ in range(steps):
        solid = rng.random() < 1 / 7
        s2 = 6 if solid else int(rng.integers(6))
        rho = (1.0 / (1 / 7)) if solid else 0.0
        x, x2 = X[s], X[s2]
        delta = 0.0 + gamma * x2 @ w - x @ w
        if method == "semi_gradient_td":
            w += alpha * rho * delta * x
        else:
            w += alpha * rho * (delta * x - gamma * x2 * (x @ h))
            h += beta * (rho * delta - x @ h) * x
        norms.append(float(np.sqrt(np.mean((X @ w) ** 2))))
        s = s2
    return np.array(norms)
