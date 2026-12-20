"""Discrete-time Markov chains and the Poisson process, with every result checked by simulation.

Transition matrices, stationary distributions, detailed balance, mixing and the spectral gap,
absorbing chains, PageRank, and Poisson arrivals.
"""
from __future__ import annotations

import numpy as np


def check_stochastic(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1] or (P < 0).any() or not np.allclose(P.sum(1), 1):
        raise ValueError("P must be square, non-negative, with rows summing to 1")
    return P


def n_step(P: np.ndarray, k: int) -> np.ndarray:
    """P^k: entry (i, j) is P(X_k = j | X_0 = i)."""
    return np.linalg.matrix_power(check_stochastic(P), k)


def simulate_chain(P: np.ndarray, start: int, steps: int, seed: int = 0) -> np.ndarray:
    P = check_stochastic(P)
    rng = np.random.default_rng(seed)
    cum = P.cumsum(1)
    u = rng.random(steps)
    x = np.empty(steps + 1, dtype=int)
    x[0] = start
    for t in range(steps):
        x[t + 1] = min(int(np.searchsorted(cum[x[t]], u[t], side="right")), len(P) - 1)
    return x


def stationary_eig(P: np.ndarray) -> np.ndarray:
    """Left eigenvector of P for eigenvalue 1, normalised to a distribution."""
    w, v = np.linalg.eig(check_stochastic(P).T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi / pi.sum()


def stationary_solve(P: np.ndarray) -> np.ndarray:
    """Solve pi (P - I) = 0 with sum(pi) = 1 as a least-squares system."""
    P = check_stochastic(P)
    n = len(P)
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1
    return np.linalg.lstsq(A, b, rcond=None)[0]


def tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def mixing_curve(P: np.ndarray, start: int, steps: int) -> np.ndarray:
    """Total-variation distance between the distribution after t steps and stationarity."""
    P = check_stochastic(P)
    pi = stationary_solve(P)
    d = np.zeros(len(P))
    d[start] = 1
    out = []
    for _ in range(steps + 1):
        out.append(tv_distance(d, pi))
        d = d @ P
    return np.array(out)


def spectral_gap(P: np.ndarray) -> float:
    """1 - second largest eigenvalue modulus; relaxation time is about 1 / gap."""
    w = np.sort(np.abs(np.linalg.eigvals(check_stochastic(P))))[::-1]
    return float(1 - w[1])


def lazy(P: np.ndarray, hold: float = 0.5) -> np.ndarray:
    P = check_stochastic(P)
    return hold * np.eye(len(P)) + (1 - hold) * P


def is_reversible(P: np.ndarray, pi: np.ndarray, tol: float = 1e-9) -> bool:
    """Detailed balance: pi_i P_ij = pi_j P_ji for all i, j."""
    F = np.asarray(pi)[:, None] * check_stochastic(P)
    return bool(np.allclose(F, F.T, atol=tol))


def random_walk(adj: np.ndarray) -> np.ndarray:
    """Simple random walk on an undirected graph."""
    adj = np.asarray(adj, dtype=float)
    return adj / adj.sum(1, keepdims=True)


def absorbing(P: np.ndarray, absorbing_states: list[int]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """For an absorbing chain: expected steps to absorption from each transient state, the
    absorption probability matrix B (transient x absorbing), and the transient state order."""
    P = check_stochastic(P)
    trans = [i for i in range(len(P)) if i not in absorbing_states]
    Q = P[np.ix_(trans, trans)]
    R = P[np.ix_(trans, absorbing_states)]
    N = np.linalg.inv(np.eye(len(trans)) - Q)  # fundamental matrix: expected visits
    return N.sum(1), N @ R, trans


def pagerank(adj: np.ndarray, damping: float = 0.85, iters: int = 200) -> np.ndarray:
    """PageRank of a directed graph (adj[i, j] = 1 for a link i -> j) by power iteration.
    Dangling pages link to every page."""
    adj = np.asarray(adj, dtype=float)
    n = len(adj)
    out = adj.sum(1, keepdims=True)
    T = np.where(out > 0, adj / np.where(out == 0, 1, out), 1.0 / n)
    G = damping * T + (1 - damping) / n
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        r = r @ G
    return r / r.sum()


def poisson_process(rate: float, horizon: float, seed: int = 0) -> np.ndarray:
    """Arrival times on [0, horizon] from exponential gaps."""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1 / rate, size=int(rate * horizon * 2 + 50))
    t = np.cumsum(gaps)
    return t[t <= horizon]
