"""Discrete hidden Markov models: forward, backward, Viterbi, Baum-Welch, and brute force.

Notation: K hidden states, M observation symbols.
  pi[i]   = p(z_1 = i)
  A[i, j] = p(z_{t+1} = j | z_t = i)        (rows sum to 1)
  B[i, k] = p(x_t = k | z_t = i)            (rows sum to 1)
Observations are integer arrays with values in 0..M-1. Time indices are 0-based in code.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.special import logsumexp


def check_params(pi: np.ndarray, A: np.ndarray, B: np.ndarray) -> None:
    """Raise ValueError unless pi, rows of A and rows of B are probability vectors."""
    for name, P in (("pi", np.atleast_2d(pi)), ("A", A), ("B", B)):
        if np.any(P < 0) or not np.allclose(P.sum(axis=1), 1.0):
            raise ValueError(f"{name} must contain probability vectors")
    if A.shape != (len(pi), len(pi)) or B.shape[0] != len(pi):
        raise ValueError("shapes of pi, A, B do not agree")


def sample(pi, A, B, T: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw hidden states z and observations x of length T."""
    z = np.empty(T, dtype=int)
    x = np.empty(T, dtype=int)
    z[0] = rng.choice(len(pi), p=pi)
    x[0] = rng.choice(B.shape[1], p=B[z[0]])
    for t in range(1, T):
        z[t] = rng.choice(len(pi), p=A[z[t - 1]])
        x[t] = rng.choice(B.shape[1], p=B[z[t]])
    return z, x


def forward(pi, A, B, x) -> tuple[np.ndarray, np.ndarray, float]:
    """Scaled forward pass.

    alpha_hat[t, i] = p(z_t = i | x_0..x_t) and c[t] = p(x_t | x_0..x_{t-1}),
    so the unscaled alpha[t, i] = p(x_0..x_t, z_t = i) equals alpha_hat[t, i] * prod_{s<=t} c[s]
    and log p(x) = sum_t log c[t].
    """
    T, K = len(x), len(pi)
    alpha = np.empty((T, K))
    c = np.empty(T)
    a = pi * B[:, x[0]]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[:, x[t]]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c, float(np.log(c).sum())


def backward(A, B, x, c) -> np.ndarray:
    """Scaled backward pass: beta_hat[t, i] = p(x_{t+1}..x_{T-1} | z_t = i) / prod_{s>t} c[s]."""
    T, K = len(x), A.shape[0]
    beta = np.empty((T, K))
    beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[:, x[t + 1]] * beta[t + 1]) / c[t + 1]
    return beta


def posteriors(pi, A, B, x) -> tuple[np.ndarray, np.ndarray, float]:
    """gamma[t, i] = p(z_t = i | x), xi[t, i, j] = p(z_t = i, z_{t+1} = j | x), and log p(x)."""
    alpha, c, ll = forward(pi, A, B, x)
    beta = backward(A, B, x, c)
    gamma = alpha * beta
    xi = (alpha[:-1, :, None] * A[None] * (B[:, x[1:]].T * beta[1:])[:, None, :]
          / c[1:, None, None])
    return gamma, xi, ll


def forward_log(pi, A, B, x) -> float:
    """log p(x) by the forward recursion in log space (an independent check of `forward`)."""
    la, lA, lB = np.log(pi), np.log(A), np.log(B)
    a = la + lB[:, x[0]]
    for t in range(1, len(x)):
        a = logsumexp(a[:, None] + lA, axis=0) + lB[:, x[t]]
    return float(logsumexp(a))


def viterbi(pi, A, B, x) -> tuple[np.ndarray, float]:
    """Most probable state path argmax_z p(z | x) and its joint log-probability log p(z, x)."""
    T, K = len(x), len(pi)
    with np.errstate(divide="ignore"):
        la, lA, lB = np.log(pi), np.log(A), np.log(B)
    delta = la + lB[:, x[0]]
    back = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        scores = delta[:, None] + lA                     # scores[i, j]: best path ending i, then i -> j
        back[t] = scores.argmax(axis=0)
        delta = scores.max(axis=0) + lB[:, x[t]]
    path = np.empty(T, dtype=int)
    path[-1] = int(delta.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path, float(delta.max())


def joint_log_prob(pi, A, B, z, x) -> float:
    """log p(z, x) for one state path z."""
    with np.errstate(divide="ignore"):
        lp = np.log(pi[z[0]]) + np.log(B[z[0], x[0]])
        for t in range(1, len(x)):
            lp += np.log(A[z[t - 1], z[t]]) + np.log(B[z[t], x[t]])
    return float(lp)


def brute_force(pi, A, B, x) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Enumerate all K^T paths: log p(x), gamma, the best path and its log p(z, x)."""
    K, T = len(pi), len(x)
    logs, paths = [], []
    for z in itertools.product(range(K), repeat=T):
        paths.append(z)
        logs.append(joint_log_prob(pi, A, B, np.array(z), x))
    logs = np.array(logs)
    ll = float(logsumexp(logs))
    w = np.exp(logs - ll)
    gamma = np.zeros((T, K))
    for z, wi in zip(paths, w):
        gamma[np.arange(T), z] += wi
    best = int(np.argmax(logs))
    return ll, gamma, np.array(paths[best]), float(logs[best])


def baum_welch(x, K: int, M: int, n_iter: int = 100, seed: int = 0, init=None, tol: float = 0.0):
    """EM for a discrete HMM from one observation sequence.

    Returns (pi, A, B, history) where history[t] is log p(x) before the t-th update.
    """
    rng = np.random.default_rng(seed)
    if init is None:
        pi = rng.dirichlet(np.ones(K))
        A = rng.dirichlet(np.ones(K) * 5, size=K)
        B = rng.dirichlet(np.ones(M) * 5, size=K)
    else:
        pi, A, B = (np.array(p, dtype=float) for p in init)
    history = []
    for _ in range(n_iter):
        gamma, xi, ll = posteriors(pi, A, B, x)
        if history and abs(ll - history[-1]) < tol:
            history.append(ll)
            break
        history.append(ll)
        pi = gamma[0]
        A = xi.sum(axis=0) / gamma[:-1].sum(axis=0)[:, None]
        B = np.stack([gamma[x == k].sum(axis=0) for k in range(M)], axis=1) / gamma.sum(axis=0)[:, None]
    return pi, A, B, history


def casino_hmm() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The 'occasionally dishonest casino' of Durbin et al. (1998): state 0 fair die, state 1 loaded.

    The loaded die shows a six (symbol 5) half the time.
    """
    pi = np.array([0.5, 0.5])
    A = np.array([[0.95, 0.05], [0.10, 0.90]])
    B = np.array([[1 / 6] * 6, [0.1] * 5 + [0.5]])
    return pi, A, B
