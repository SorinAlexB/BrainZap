"""Model-based reinforcement learning, chapter 11.8.

* a slippery gridworld given as arrays (P, R) so that a model can be learned and solved exactly;
* a tabular model fitted from counts, and value iteration on it;
* Dyna-Q and Dyna-Q+ on small mazes;
* a tiny neural dynamics model of an inverted pendulum, with random-shooting planning.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

# ------------------------------------------------------------ a tabular MDP and its exact solution


def slippery_grid(n: int = 4, slip: float = 0.2):
    """n x n gridworld, goal in the bottom-right (terminal), reward -1 per step.

    With probability 1 - slip the chosen move happens; with probability slip a uniformly random one of the
    four moves happens instead. Moving into a wall leaves the agent in place.
    Returns (P, R, terminal) with P[s, a, s'] and R[s, a].
    """
    S, A = n * n, 4
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    P, R = np.zeros((S, A, S)), -np.ones((S, A))
    terminal = np.zeros(S, bool)
    terminal[S - 1] = True
    for s in range(S):
        if terminal[s]:
            P[s, :, s], R[s, :] = 1.0, 0.0
            continue
        r, c = divmod(s, n)
        for a in range(A):
            for a2 in range(A):
                prob = (1 - slip) * (a2 == a) + slip / A
                dr, dc = moves[a2]
                r2, c2 = min(max(r + dr, 0), n - 1), min(max(c + dc, 0), n - 1)
                P[s, a, r2 * n + c2] += prob
    return P, R, terminal


def value_iteration(P, R, terminal, gamma: float, sweeps: int = 500, tol: float = 1e-10):
    """Q-value iteration on the arrays (P, R): Q = R + gamma P max_a' Q. Returns Q of shape (S, A)."""
    Q = np.zeros(R.shape)
    for _ in range(sweeps):
        V = np.where(terminal, 0.0, Q.max(axis=1))
        Q_new = R + gamma * P @ V
        if np.abs(Q_new - Q).max() < tol:
            return Q_new
        Q = Q_new
    return Q


def evaluate_policy(P, R, terminal, gamma: float, policy: np.ndarray) -> np.ndarray:
    """Exact value of a policy in the MDP (P, R). `policy` is an (S, A) matrix of probabilities or an (S,) array of actions."""
    S, A = R.shape
    policy = np.asarray(policy)
    if policy.ndim == 1:
        policy = np.eye(A)[policy]
    P_pi, r_pi = np.einsum("sa,sat->st", policy, P), (policy * R).sum(axis=1)
    live = ~terminal
    v = np.zeros(S)
    v[live] = np.linalg.solve(np.eye(live.sum()) - gamma * P_pi[np.ix_(live, live)], r_pi[live])
    return v


def evaluate_greedy(P, R, terminal, gamma: float, Q) -> np.ndarray:
    """Exact value of the policy that is greedy with respect to Q, in the MDP (P, R)."""
    return evaluate_policy(P, R, terminal, gamma, np.asarray(Q).argmax(axis=1))


def sample_transitions(P, R, n: int, seed: int = 0):
    """n independent transitions: (s, a) uniform over non-terminal pairs, then s' ~ P[s, a]. Returns arrays s, a, r, s2."""
    rng = np.random.default_rng(seed)
    S, A = R.shape
    live = np.flatnonzero(P[np.arange(S), :, np.arange(S)].min(axis=1) < 1.0)  # states that can change
    s = rng.choice(live, size=n)
    a = rng.integers(0, A, size=n)
    cum = P[s, a].cumsum(axis=1)
    s2 = (rng.random(n)[:, None] > cum).sum(axis=1)
    return s, a, R[s, a], s2


def fit_tabular_model(s, a, r, s2, n_states: int, n_actions: int, unseen_reward: float = 0.0):
    """Maximum-likelihood model from counts: P_hat = N(s, a, s') / N(s, a), R_hat = mean reward.

    A pair never seen is modelled as a self-loop with reward `unseen_reward`.
    """
    counts = np.zeros((n_states, n_actions, n_states))
    np.add.at(counts, (s, a, s2), 1.0)
    rsum = np.zeros((n_states, n_actions))
    np.add.at(rsum, (s, a), r)
    n_sa = counts.sum(axis=2)
    P_hat = np.zeros_like(counts)
    R_hat = np.full((n_states, n_actions), unseen_reward)
    seen = n_sa > 0
    P_hat[seen] = counts[seen] / n_sa[seen][:, None]
    R_hat[seen] = rsum[seen] / n_sa[seen]
    for st, ac in zip(*np.nonzero(~seen)):
        P_hat[st, ac, st] = 1.0
    return P_hat, R_hat, n_sa


def q_learning_pass(s, a, r, s2, terminal, gamma: float, alpha: float, passes: int, n_states: int, n_actions: int,
                    seed: int = 0):
    """Plain Q-learning over a fixed dataset of transitions, `passes` times in a fresh random order each pass."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((n_states, n_actions))
    for _ in range(passes):
        for i in rng.permutation(len(s)):
            target = r[i] + (0.0 if terminal[s2[i]] else gamma * Q[s2[i]].max())
            Q[s[i], a[i]] += alpha * (target - Q[s[i], a[i]])
    return Q


# ------------------------------------------------------------ mazes


class Maze:
    """A grid maze with walls; start and goal cells; reward 1 on reaching the goal, 0 otherwise.

    Actions 0 up, 1 down, 2 left, 3 right. Moving into a wall or the border leaves the agent in place.
    Cells are numbered row * n_cols + col.
    """

    n_actions = 4
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def __init__(self, n_rows, n_cols, walls, start, goal):
        self.n_rows, self.n_cols = n_rows, n_cols
        self.walls, self.start, self.goal = set(walls), start, goal
        self.n_states = n_rows * n_cols
        self.s = start

    def cell(self, r, c) -> int:
        return r * self.n_cols + c

    def reset(self) -> int:
        self.s = self.cell(*self.start)
        return self.s

    def step(self, a: int):
        r, c = divmod(self.s, self.n_cols)
        dr, dc = self.moves[a]
        r2, c2 = r + dr, c + dc
        if 0 <= r2 < self.n_rows and 0 <= c2 < self.n_cols and (r2, c2) not in self.walls:
            r, c = r2, c2
        self.s = self.cell(r, c)
        done = (r, c) == self.goal
        return self.s, 1.0 if done else 0.0, done

    def shortest_path_length(self) -> int:
        """Breadth-first search from the start to the goal."""
        frontier, seen, d = [self.start], {self.start}, 0
        while frontier:
            if self.goal in frontier:
                return d
            nxt = []
            for r, c in frontier:
                for dr, dc in self.moves:
                    p = (r + dr, c + dc)
                    if 0 <= p[0] < self.n_rows and 0 <= p[1] < self.n_cols and p not in self.walls and p not in seen:
                        seen.add(p)
                        nxt.append(p)
            frontier, d = nxt, d + 1
        raise ValueError("goal unreachable")


def dyna_maze() -> Maze:
    """A 6 x 9 maze with three wall segments, in the spirit of Sutton and Barto's Example 8.1."""
    walls = [(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)]
    return Maze(6, 9, walls, start=(2, 0), goal=(0, 8))


class BlockingMaze(Maze):
    """Sutton and Barto's Example 8.2 setting: a wall across the maze with one gap that moves.

    Until time step `change_at` (counted over all episodes) the gap is at the right end of the wall; afterwards it
    is at the left end. Call `tick()` once per environment step through `step`.
    """

    def __init__(self, change_at: int = 1000):
        walls = [(3, c) for c in range(8)]       # gap at column 8
        super().__init__(6, 9, walls, start=(5, 3), goal=(0, 8))
        self.change_at, self.t = change_at, 0

    def step(self, a: int):
        self.t += 1
        if self.t == self.change_at:
            self.walls = {(3, c) for c in range(1, 9)}   # gap now at column 0
        return super().step(a)


# ------------------------------------------------------------ Dyna-Q and Dyna-Q+


def dyna_q(env, total_steps: int, n_planning: int, alpha: float = 0.1, eps: float = 0.1, gamma: float = 0.95,
           kappa: float = 0.0, seed: int = 0, max_episodes: int | None = None):
    """Dyna-Q (Sutton 1990); with kappa > 0, Dyna-Q+ (Sutton and Barto 2018, Section 8.3).

    Each real step: act epsilon-greedily, apply one Q-learning update, record (reward, next state, done) in a
    deterministic model, then do `n_planning` Q-learning updates on pairs (s, a) drawn uniformly from those
    experienced so far. Dyna-Q+ adds kappa * sqrt(tau) to the planned reward, where tau is the number of real
    steps since that pair was last tried, and lets every action be planned from any visited state.
    Returns (Q, steps per finished episode, cumulative reward after every real step).
    """
    rng = np.random.default_rng(seed)
    nS, nA = env.n_states, env.n_actions
    Q = np.zeros((nS, nA))
    model: dict[tuple[int, int], tuple[float, int, bool]] = {}
    last_tried: dict[tuple[int, int], int] = {}
    pairs: list[tuple[int, int]] = []
    visited = set()
    ep_steps, ep_len, cum = [], 0, np.zeros(total_steps)
    total_reward = 0.0
    s = env.reset()
    for t in range(1, total_steps + 1):
        if rng.random() < eps:
            a = int(rng.integers(nA))
        else:
            a = int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
        s2, r, done = env.step(a)
        Q[s, a] += alpha * (r + (0.0 if done else gamma * Q[s2].max()) - Q[s, a])
        if kappa > 0 and s not in visited:
            for a0 in range(nA):
                if (s, a0) not in model:
                    model[(s, a0)] = (0.0, s, False)
                    last_tried[(s, a0)] = 0
                    pairs.append((s, a0))
        visited.add(s)
        if (s, a) not in model:
            pairs.append((s, a))
        model[(s, a)] = (r, s2, done)
        last_tried[(s, a)] = t
        for _ in range(n_planning):
            ps, pa = pairs[int(rng.integers(len(pairs)))]
            pr, ps2, pdone = model[(ps, pa)]
            if kappa > 0:
                pr = pr + kappa * np.sqrt(t - last_tried[(ps, pa)])
            Q[ps, pa] += alpha * (pr + (0.0 if pdone else gamma * Q[ps2].max()) - Q[ps, pa])
        total_reward += r
        cum[t - 1] = total_reward
        ep_len += 1
        if done:
            ep_steps.append(ep_len)
            ep_len = 0
            s = env.reset()
            if max_episodes is not None and len(ep_steps) >= max_episodes:
                return Q, ep_steps, cum[:t]
        else:
            s = s2
    return Q, ep_steps, cum


# ------------------------------------------------------------ a learned dynamics model and planning by random shooting


class Pendulum:
    """An inverted pendulum with a bounded push. State (theta, omega); theta = 0 is upright.

    omega' = G sin(theta) - DAMP omega + u,  u in [-U_MAX, U_MAX]; semi-implicit Euler with step DT.
    Without control the upright position is unstable. Cost per step: theta^2 + 0.1 omega^2 + 0.001 u^2.
    """

    G, DAMP, DT, U_MAX = 10.0, 0.2, 0.05, 6.0
    obs_dim = 2

    @staticmethod
    def step_batch(state: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Vectorised true dynamics: state (N, 2), u (N,) -> next state (N, 2)."""
        theta, omega = state[:, 0], state[:, 1]
        u = np.clip(u, -Pendulum.U_MAX, Pendulum.U_MAX)
        omega2 = omega + Pendulum.DT * (Pendulum.G * np.sin(theta) - Pendulum.DAMP * omega + u)
        theta2 = theta + Pendulum.DT * omega2
        return np.stack([theta2, omega2], axis=1)

    @staticmethod
    def cost(state: np.ndarray, u: np.ndarray) -> np.ndarray:
        return state[:, 0] ** 2 + 0.1 * state[:, 1] ** 2 + 0.001 * u ** 2


def collect_pendulum_data(n: int, seed: int = 0):
    """n random transitions: states uniform in theta in [-1, 1], omega in [-2, 2], u uniform in the action range."""
    rng = np.random.default_rng(seed)
    state = np.stack([rng.uniform(-1, 1, n), rng.uniform(-2, 2, n)], axis=1)
    u = rng.uniform(-Pendulum.U_MAX, Pendulum.U_MAX, n)
    return state, u, Pendulum.step_batch(state, u)


class DynamicsMLP(nn.Module):
    """Predicts the change in state from (state, action): next = state + f(state, u)."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 2))
        self.scale = torch.tensor([1.0, 2.0, Pendulum.U_MAX])

    def forward(self, state: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, u[:, None]], dim=1) / self.scale
        return state + 0.1 * self.net(x)

    @torch.no_grad()
    def step_batch(self, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Same interface as Pendulum.step_batch, so planners can use either."""
        u = np.clip(u, -Pendulum.U_MAX, Pendulum.U_MAX)
        out = self(torch.as_tensor(state, dtype=torch.float32), torch.as_tensor(u, dtype=torch.float32))
        return out.numpy().astype(float)


def fit_dynamics(state, u, next_state, epochs: int = 300, lr: float = 3e-3, hidden: int = 64, seed: int = 0):
    """Fit DynamicsMLP by full-batch Adam on the squared one-step error. Returns (model, final training loss)."""
    torch.manual_seed(seed)
    model = DynamicsMLP(hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    S, U, N = (torch.as_tensor(x, dtype=torch.float32) for x in (state, u, next_state))
    for _ in range(epochs):
        loss = ((model(S, U) - N) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, float(loss.detach())


def rollout_error(model_step, true_step, state0: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Open-loop prediction error versus horizon.

    state0: (N, 2); actions: (N, H). Both models start at state0 and apply the same actions.
    Returns the mean Euclidean distance between the two predicted states after 1..H steps.
    """
    a, b, errs = state0.copy(), state0.copy(), []
    for k in range(actions.shape[1]):
        a, b = model_step(a, actions[:, k]), true_step(b, actions[:, k])
        errs.append(np.linalg.norm(a - b, axis=1).mean())
    return np.array(errs)


def random_shooting(model_step, state: np.ndarray, horizon: int, n_candidates: int, rng, gamma: float = 1.0) -> float:
    """Pick the first action of the best of `n_candidates` random action sequences, scored with the model.

    This is planning at decision time: no value function, only the model and the cost.
    """
    u_seq = rng.uniform(-Pendulum.U_MAX, Pendulum.U_MAX, size=(n_candidates, horizon))
    s = np.repeat(state[None, :], n_candidates, axis=0)
    total = np.zeros(n_candidates)
    for k in range(horizon):
        total += gamma**k * Pendulum.cost(s, u_seq[:, k])
        s = model_step(s, u_seq[:, k])
    total += gamma**horizon * Pendulum.cost(s, np.zeros(n_candidates))
    return float(u_seq[np.argmin(total), 0])


def run_controller(controller, steps: int = 100, seed: int = 0) -> float:
    """Total cost of one episode under `controller(state) -> u`, starting from theta in [-0.4, 0.4], omega = 0."""
    rng = np.random.default_rng(seed)
    state = np.array([[rng.uniform(-0.4, 0.4), 0.0]])
    total = 0.0
    for _ in range(steps):
        u = np.array([controller(state[0])])
        total += float(Pendulum.cost(state, u)[0])
        state = Pendulum.step_batch(state, u)
    return total
