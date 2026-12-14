"""Reference solutions for the chapter 9.7 exercises.

Exercise 1 (KL between two Gaussians). For q = N(m1, s1^2) and p = N(m2, s2^2):
KL(q || p) = log(s2 / s1) + (s1^2 + (m1 - m2)^2) / (2 s2^2) - 1/2.
With m2 = 0, s2 = 1 this is the chapter's 1/2 (m1^2 + s1^2 - 1 - log s1^2). It is not symmetric:
KL(N(1, 0.5^2) || N(0, 1)) = 0.818 but KL(N(0, 1) || N(1, 0.5^2)) = 2.807, because the second
penalizes q for putting mass where p has almost none.

Exercise 2 (the best q). Maximizing the ELBO over q = N(m, v) recovers the exact posterior in the
linear-Gaussian model, because the gap log p(x) - ELBO is KL(q || posterior), which is zero only at
the posterior and the posterior is Gaussian. Log-variance is optimized so that v stays positive.

Exercise 3 (importance-weighted bound). With weights w_k = p(x, z_k) / q(z_k), z_k ~ q, the quantity
log mean_k w_k has expectation L_K, and L_1 = ELBO <= L_K <= L_{K+1} <= log p(x) (Burda et al. 2016):
the mean of K weights is an unbiased estimate of p(x), and averaging more of them makes the
log less biased (Jensen's gap shrinks).

Exercise 4 (variances). With f(z) = z^2, z = mu + e, e ~ N(0, 1): the reparameterized sample is 2(mu + e)
with variance 4. The score-function sample is z^2 e = mu^2 e + 2 mu e^2 + e^3, whose second moment is
mu^4 + 18 mu^2 + 15 using E e^2 = 1, E e^4 = 3, E e^6 = 15 and the odd moments 0; subtracting the squared mean
(2 mu)^2 = 4 mu^2 gives mu^4 + 14 mu^2 + 15.

Exercise 5 (active units). As sigma grows, the weight 1/(2 sigma^2) on squared error falls, so a nat spent on
the KL buys less reconstruction and the optimum uses fewer latent dimensions, ending in posterior collapse.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize

from autoencoders_vae import LinearGaussian, kl_per_dimension, train_vae


def kl_gaussians(m1: float, s1: float, m2: float, s2: float) -> float:
    """KL( N(m1, s1^2) || N(m2, s2^2) ) in nats."""
    return math.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5


def best_gaussian_q(model: LinearGaussian, x: float) -> tuple[float, float]:
    """Gaussian q = N(m, v) maximizing the ELBO for one observation, found numerically."""
    def neg_elbo(params: np.ndarray) -> float:
        return -model.elbo(x, float(params[0]), math.exp(float(params[1])))

    res = optimize.minimize(neg_elbo, x0=np.array([0.0, 0.0]), method="Nelder-Mead",
                            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 2000})
    return float(res.x[0]), math.exp(float(res.x[1]))


def iwae_bound(model: LinearGaussian, x: float, m: float, v: float, k: int,
               n_rep: int = 2000, seed: int = 0) -> float:
    """Average over n_rep repeats of log( (1/k) sum_j p(x, z_j) / q(z_j) ), z_j ~ N(m, v)."""
    rng = np.random.default_rng(seed)
    z = m + math.sqrt(v) * rng.normal(size=(n_rep, k))
    log_joint = (-0.5 * math.log(2 * math.pi) - 0.5 * z ** 2
                 - 0.5 * math.log(2 * math.pi) - math.log(model.s)
                 - 0.5 * ((x - model.a * z - model.b) / model.s) ** 2)
    log_q = -0.5 * math.log(2 * math.pi) - 0.5 * math.log(v) - 0.5 * (z - m) ** 2 / v
    log_w = log_joint - log_q
    mx = log_w.max(1, keepdims=True)
    return float((mx[:, 0] + np.log(np.exp(log_w - mx).mean(1))).mean())


def grad_variances(mu: float, n: int = 200_000, seed: int = 0) -> tuple[float, float]:
    """Sample variances of the reparameterized and score-function estimates of d/dmu E[z^2], z ~ N(mu, 1)."""
    from autoencoders_vae import grad_reparam, grad_score
    return float(grad_reparam(mu, n, seed).var()), float(grad_score(mu, n, seed).var())


def score_variance_exact(mu: float) -> float:
    """Exact variance of the score-function estimate: mu^4 + 14 mu^2 + 15."""
    return mu ** 4 + 14 * mu ** 2 + 15


def active_units(model, X: np.ndarray, threshold: float = 0.1) -> int:
    """Number of latent dimensions whose average KL on X exceeds `threshold` nats."""
    return int((kl_per_dimension(model, X) > threshold).sum())


def active_units_vs_sigma(X: np.ndarray, sigmas=(0.1, 1.0), epochs: int = 20, seed: int = 0) -> dict[float, int]:
    """Train one VAE per sigma and return the number of active units of each."""
    return {s: active_units(train_vae(X, k=8, epochs=epochs, sigma=s, seed=seed)[0], X) for s in sigmas}


__all__ = ["kl_gaussians", "best_gaussian_q", "iwae_bound", "grad_variances", "score_variance_exact",
           "active_units", "active_units_vs_sigma"]
