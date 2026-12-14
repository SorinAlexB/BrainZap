"""Reference solutions for the chapter 3.14 exercises.

Exercise 1. dH/dtheta = log((1 - theta)/theta), zero at theta = 1/2, and the second
derivative -1/(theta (1 - theta)) is negative, so the maximum is H(1/2) = log 2 = 1 bit.

Exercise 3 (Gaussian KL). With p = N(m1, s1^2), q = N(m2, s2^2):
log p(x) - log q(x) = log(s2/s1) - (x - m1)^2/(2 s1^2) + (x - m2)^2/(2 s2^2).
Taking E_p: E[(x - m1)^2] = s1^2 and E[(x - m2)^2] = s1^2 + (m1 - m2)^2, so
KL = log(s2/s1) + (s1^2 + (m1 - m2)^2)/(2 s2^2) - 1/2.

Exercise 5. Forward KL(p||q) is an average over p, so q must cover both modes:
the best Gaussian matches the mixture's mean and variance (it sits between the
peaks and is wide). Reverse KL(q||p) is an average over q, so q is punished for
mass where p is small: the best Gaussian sits on one peak with roughly that
peak's width.
"""
from __future__ import annotations

import numpy as np

from information_theory import entropy, kl_divergence


def binary_entropy(theta: float, base: float = 2) -> float:
    """Entropy of a coin with P(heads) = theta."""
    return entropy([theta, 1 - theta], base)


def perplexity(token_log_probs) -> float:
    """exp of the average negative log-probability (nats) the model gave the observed tokens."""
    return float(np.exp(-np.mean(token_log_probs)))


def gaussian_kl(m1: float, s1: float, m2: float, s2: float) -> float:
    """KL(N(m1, s1^2) || N(m2, s2^2)) in nats."""
    return float(np.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5)


def information_gain(labels, mask) -> float:
    """H(labels) minus the size-weighted entropy of labels within each side of a boolean split (nats)."""
    labels, mask = np.asarray(labels), np.asarray(mask, dtype=bool)

    def h(y):
        _, counts = np.unique(y, return_counts=True)
        return entropy(counts / counts.sum())

    n = labels.size
    left, right = labels[mask], labels[~mask]
    cond = sum(part.size / n * h(part) for part in (left, right) if part.size)
    return h(labels) - cond


def _discretized_gaussian(x, mu, sigma):
    w = np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    return w / w.sum()


def fit_gaussian_kl(p, x, direction: str, mus, sigmas) -> tuple[float, float]:
    """Grid-search the Gaussian (mu, sigma) on points x minimizing KL(p||q) ('forward')
    or KL(q||p) ('reverse'), where p is a probability vector over x."""
    best, best_val = None, np.inf
    for mu in mus:
        for s in sigmas:
            q = _discretized_gaussian(x, mu, s)
            val = kl_divergence(p, q) if direction == "forward" else kl_divergence(q, p)
            if val < best_val:
                best, best_val = (float(mu), float(s)), val
    return best
