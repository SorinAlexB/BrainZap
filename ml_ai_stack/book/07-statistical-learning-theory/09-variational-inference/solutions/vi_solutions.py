"""Reference solutions for the chapter 7.9 exercises.

Exercise 1. ELBO(q) = sum_z q(z) [log p(x, z) - log q(z)] and
log p(x) = ELBO(q) + KL(q || p(z | x)). Because KL >= 0, the ELBO never exceeds log p(x).

Exercise 2. For Gaussians, KL(N(m1, s1^2) || N(m2, s2^2)) = log(s2 / s1) + (s1^2 + (m1 - m2)^2) / (2 s2^2) - 1/2.
It is not symmetric: KL(N(0, 1) || N(0, 4)) = log 2 + 1/8 - 1/2 = 0.318 but KL(N(0, 4) || N(0, 1)) = -log 2 + 2 - 1/2 = 0.807.

Exercise 3. For f(w) = w^2 and w ~ N(m, s^2), d/dm E[f] = 2m. The reparameterization estimator
averages 2 (m + s eps); its standard deviation is 2 s / sqrt(n), exactly 1.0 for s = 0.5, n = 1.
The score-function estimator averages w^2 (w - m) / s^2 and is much noisier: about 4.7 for
m = 1, s = 0.5, n = 1 (measured), because it multiplies a noisy f(w) by a noisy score.
Both are unbiased; the reparameterization estimator needs f to be differentiable.

Exercise 4. For the target N(0, [[1, rho], [rho, 1]]) the best fully factorized q has variance
1 - rho^2 in each coordinate (the inverse of the diagonal precision), and
KL(q || p) = -1/2 log(1 - rho^2), which grows without bound as |rho| -> 1.

Exercise 5. With K samples z_k ~ q and weights w_k = p(x, z_k) / q(z_k), the bound
L_K = E[log (1/K) sum_k w_k] satisfies ELBO = L_1 <= L_2 <= ... <= log p(x)
(Burda, Grosse, Salakhutdinov 2016). Jensen's inequality gives L_K <= log p(x) since E[mean w] = p(x).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from vi_scratch import normal_pdf


def elbo_discrete(log_joint: np.ndarray, q: np.ndarray) -> float:
    """Exercise 1: ELBO for a discrete latent. log_joint[k] = log p(x, z = k); q[k] sums to 1."""
    q = np.asarray(q, float)
    mask = q > 0
    return float(np.sum(q[mask] * (np.asarray(log_joint)[mask] - np.log(q[mask]))))


def kl_gaussian(m1: float, s1: float, m2: float, s2: float) -> float:
    """Exercise 2: KL(N(m1, s1^2) || N(m2, s2^2))."""
    return float(np.log(s2 / s1) + (s1**2 + (m1 - m2) ** 2) / (2 * s2**2) - 0.5)


def grad_estimator_std(kind: str, m: float, s: float, n: int, n_rep: int, rng: np.random.Generator) -> tuple[float, float]:
    """Exercise 3: mean and standard deviation over n_rep repetitions of an n-sample estimate
    of d/dm E[w^2], w ~ N(m, s^2). kind is 'reparam' or 'score'."""
    est = np.empty(n_rep)
    for r in range(n_rep):
        eps = rng.standard_normal(n)
        w = m + s * eps
        est[r] = np.mean(2 * w) if kind == "reparam" else np.mean(w**2 * eps / s)
    return float(est.mean()), float(est.std())


def meanfield_gaussian(rho: float) -> tuple[float, float]:
    """Exercise 4: (variance of each factor, KL(q || p)) for the best factorized q of a unit-variance
    bivariate normal with correlation rho."""
    return 1 - rho**2, float(-0.5 * np.log(1 - rho**2))


def iw_bound(x: float, m: float, s: float, k: int, n_rep: int, rng: np.random.Generator) -> float:
    """Exercise 5: importance-weighted bound L_K for z ~ N(0, 1), x | z ~ N(z, 1), q = N(m, s^2)."""
    z = m + s * rng.standard_normal((n_rep, k))
    log_w = (np.log(normal_pdf(x, z, 1.0)) + np.log(normal_pdf(z, 0.0, 1.0)) - np.log(normal_pdf(z, m, s)))
    return float(np.mean(logsumexp(log_w, axis=1) - np.log(k)))
