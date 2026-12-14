"""Differential privacy building blocks: Laplace and Gaussian mechanisms,
randomized response, empirical privacy-loss checks, and an RDP accountant
for the subsampled Gaussian mechanism (the one DP-SGD uses)."""
from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import norm


def laplace_mechanism(value, sensitivity: float, epsilon: float,
                      rng: np.random.Generator, size=None):
    """Return value + Laplace(0, sensitivity / epsilon) noise. This is epsilon-DP
    for a query whose L1 sensitivity is `sensitivity`."""
    if epsilon <= 0 or sensitivity <= 0:
        raise ValueError("epsilon and sensitivity must be positive")
    return value + rng.laplace(0.0, sensitivity / epsilon, size=size)


def gaussian_sigma_classic(sensitivity: float, epsilon: float, delta: float) -> float:
    """sigma = sensitivity * sqrt(2 ln(1.25/delta)) / epsilon.

    Sufficient for (epsilon, delta)-DP when 0 < epsilon < 1 (Dwork and Roth 2014,
    Appendix A). It is not tight, and not valid for epsilon >= 1."""
    if not 0 < epsilon < 1:
        raise ValueError("the classic calibration needs 0 < epsilon < 1")
    return sensitivity * math.sqrt(2 * math.log(1.25 / delta)) / epsilon


def gaussian_mechanism(value, sigma: float, rng: np.random.Generator, size=None):
    """Return value + N(0, sigma^2) noise."""
    return value + rng.normal(0.0, sigma, size=size)


def gaussian_delta(epsilon: float, sigma: float, sensitivity: float = 1.0) -> float:
    """Exact smallest delta such that the Gaussian mechanism with noise scale
    sigma is (epsilon, delta)-DP for L2 sensitivity `sensitivity`
    (Balle and Wang 2018, Theorem 8)."""
    a = sensitivity / (2 * sigma)
    b = epsilon * sigma / sensitivity
    return float(norm.cdf(a - b) - math.exp(epsilon) * norm.cdf(-a - b))


def gaussian_epsilon(delta: float, sigma: float, sensitivity: float = 1.0) -> float:
    """Smallest epsilon with gaussian_delta(epsilon, sigma) <= delta, by bisection."""
    lo, hi = 0.0, 1.0
    while gaussian_delta(hi, sigma, sensitivity) > delta:
        hi *= 2
        if hi > 1e6:
            raise ValueError("sigma is too small for this delta")
    for _ in range(100):
        mid = (lo + hi) / 2
        if gaussian_delta(mid, sigma, sensitivity) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def empirical_epsilon(out_d: np.ndarray, out_d2: np.ndarray, thresholds) -> float:
    """Largest log-ratio log P[M(D) in S] / P[M(D') in S] (either direction)
    over the sets S = {x <= t} and S = {x > t}, estimated from samples.

    A lower estimate of the true privacy loss: it only inspects these sets."""
    best = 0.0
    for t in thresholds:
        for a, b in ((out_d <= t, out_d2 <= t), (out_d > t, out_d2 > t)):
            p, q = a.mean(), b.mean()
            if p > 0 and q > 0:
                best = max(best, abs(math.log(p / q)))
    return best


def empirical_delta(out_d: np.ndarray, out_d2: np.ndarray, epsilon: float,
                    thresholds) -> float:
    """max over S = {x > t} of P[M(D) in S] - e^epsilon P[M(D') in S]."""
    best = 0.0
    for t in thresholds:
        best = max(best, (out_d > t).mean() - math.exp(epsilon) * (out_d2 > t).mean())
    return best


# --- Randomized response (Warner 1965) -----------------------------------

def randomized_response(truth: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Coin-flip protocol: flip a coin; on heads answer truthfully, on tails
    flip again and answer yes on heads, no on tails. It is ln(3)-DP per person."""
    first = rng.random(truth.shape) < 0.5
    second = rng.random(truth.shape) < 0.5
    return np.where(first, truth, second)


def randomized_response_estimate(reported: np.ndarray) -> float:
    """Unbiased estimate of the true yes-rate: P(report yes) = 1/4 + pi/2."""
    return 2 * float(reported.mean()) - 0.5


# --- RDP accountant for the subsampled Gaussian mechanism ------------------

def rdp_sampled_gaussian(q: float, sigma: float, alpha: int) -> float:
    """Renyi DP of order `alpha` (integer >= 2) for one step of the Gaussian
    mechanism (noise multiplier sigma, sensitivity 1) applied to a Poisson
    subsample with rate q (Mironov, Talwar, Zhang 2019)."""
    if alpha < 2 or int(alpha) != alpha:
        raise ValueError("alpha must be an integer >= 2")
    if q == 0:
        return 0.0
    if q == 1:
        return alpha / (2 * sigma ** 2)
    k = np.arange(alpha + 1)
    log_binom = gammaln(alpha + 1) - gammaln(k + 1) - gammaln(alpha - k + 1)
    log_terms = (log_binom + (alpha - k) * math.log1p(-q) + k * math.log(q)
                 + (k * k - k) / (2 * sigma ** 2))
    return float(logsumexp(log_terms)) / (alpha - 1)


def dp_sgd_epsilon(q: float, sigma: float, steps: int, delta: float,
                   alphas=range(2, 257)) -> float:
    """(epsilon, delta) after `steps` steps: compose RDP by addition, then convert
    with epsilon = rdp + log(1/delta) / (alpha - 1), minimised over alpha
    (Mironov 2017). Looser than the conversions used in production libraries."""
    best = math.inf
    for a in alphas:
        eps = steps * rdp_sampled_gaussian(q, sigma, a) + math.log(1 / delta) / (a - 1)
        best = min(best, eps)
    return best
