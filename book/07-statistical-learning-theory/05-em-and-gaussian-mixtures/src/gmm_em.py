"""Gaussian mixture models fitted by expectation-maximization, from scratch.

Works for any dimension D (1-D data is passed as shape (n, 1)). Covariances are
full D x D matrices. The update rules and the regularization match
scikit-learn's GaussianMixture(covariance_type="full"), so the two can be
compared number for number.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp


def log_gaussian(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """log N(x | mean, cov) for every row of X, using a Cholesky factor of cov."""
    X = np.atleast_2d(X)
    D = X.shape[1]
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (X - mean).T)                 # L z = x - mean
    maha = np.sum(z**2, axis=0)                          # (x - m)^T cov^{-1} (x - m)
    log_det = 2 * np.sum(np.log(np.diag(L)))
    return -0.5 * (D * np.log(2 * np.pi) + log_det + maha)


def log_joint(X: np.ndarray, weights: np.ndarray, means: np.ndarray,
              covs: np.ndarray) -> np.ndarray:
    """Matrix of log(pi_k) + log N(x_n | mu_k, Sigma_k), shape (n, K)."""
    return np.column_stack([np.log(w) + log_gaussian(X, m, c)
                            for w, m, c in zip(weights, means, covs)])


def e_step(X: np.ndarray, weights, means, covs) -> tuple[np.ndarray, float]:
    """Responsibilities r_nk = p(z_n = k | x_n) and the total log-likelihood."""
    lj = log_joint(X, weights, means, covs)
    log_px = logsumexp(lj, axis=1)                       # log p(x_n), computed stably
    return np.exp(lj - log_px[:, None]), float(log_px.sum())


def m_step(X: np.ndarray, resp: np.ndarray, reg_covar: float = 0.0):
    """Closed-form maximizers of the expected complete-data log-likelihood."""
    n, D = X.shape
    Nk = resp.sum(axis=0)                                # effective counts
    weights = Nk / n
    means = (resp.T @ X) / Nk[:, None]
    covs = np.empty((len(Nk), D, D))
    for k in range(len(Nk)):
        diff = X - means[k]
        covs[k] = (resp[:, k, None] * diff).T @ diff / Nk[k] + reg_covar * np.eye(D)
    return weights, means, covs


def log_likelihood(X: np.ndarray, weights, means, covs) -> float:
    """sum_n log sum_k pi_k N(x_n | mu_k, Sigma_k)."""
    return float(logsumexp(log_joint(X, weights, means, covs), axis=1).sum())


@dataclass
class GMMResult:
    weights: np.ndarray
    means: np.ndarray
    covs: np.ndarray
    history: list[float] = field(default_factory=list)   # log-likelihood before each M-step
    n_iter: int = 0
    converged: bool = False

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return e_step(np.atleast_2d(X), self.weights, self.means, self.covs)[0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def init_params(X: np.ndarray, K: int, seed: int = 0):
    """Means at K distinct random data points, shared data covariance, equal weights."""
    rng = np.random.default_rng(seed)
    means = X[rng.choice(len(X), size=K, replace=False)].copy()
    cov = np.atleast_2d(np.cov(X.T)) + 1e-6 * np.eye(X.shape[1])
    return np.full(K, 1.0 / K), means, np.repeat(cov[None], K, axis=0)


def fit_gmm(X: np.ndarray, K: int, init=None, max_iter: int = 500, tol: float = 1e-8,
            reg_covar: float = 0.0, seed: int = 0) -> GMMResult:
    """Run EM until the mean log-likelihood per point changes by less than `tol`.

    `init` is an optional (weights, means, covs) tuple. Each iteration is an
    E-step, an M-step, then the convergence check, the same order as
    scikit-learn. history[t] is the total log-likelihood of the parameters
    after t M-steps; the last entry belongs to the returned parameters.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    weights, means, covs = init if init is not None else init_params(X, K, seed)
    weights, means, covs = np.array(weights, float), np.array(means, float), np.array(covs, float)
    history: list[float] = []
    converged = False
    for it in range(1, max_iter + 1):
        resp, ll = e_step(X, weights, means, covs)
        history.append(ll)
        weights, means, covs = m_step(X, resp, reg_covar)
        if len(history) > 1 and abs(history[-1] - history[-2]) / len(X) < tol:
            converged = True
            break
    history.append(log_likelihood(X, weights, means, covs))
    return GMMResult(weights, means, covs, history, it, converged)


def n_free_parameters(K: int, D: int) -> int:
    """(K - 1) weights + K D means + K D (D + 1) / 2 covariance entries."""
    return (K - 1) + K * D + K * D * (D + 1) // 2


def bic(X: np.ndarray, result: GMMResult) -> float:
    """Bayesian information criterion -2 log L + p ln n (lower is better)."""
    X = np.atleast_2d(X) if np.ndim(X) > 1 else np.asarray(X)[:, None]
    n, D = X.shape
    ll = log_likelihood(X, result.weights, result.means, result.covs)
    return -2 * ll + n_free_parameters(len(result.weights), D) * np.log(n)


# ---------------------------------------------------------------------------
# Gradients of the log-likelihood: the quantities the M-step sets to zero
# ---------------------------------------------------------------------------

def grad_means(X: np.ndarray, weights, means, covs) -> np.ndarray:
    """d log p(X) / d mu_k = sum_n r_nk Sigma_k^-1 (x_n - mu_k); shape (K, D)."""
    resp, _ = e_step(X, weights, means, covs)
    out = np.empty_like(np.asarray(means, dtype=float))
    for k in range(len(weights)):
        out[k] = np.linalg.solve(covs[k], (resp[:, k, None] * (X - means[k])).sum(axis=0))
    return out


def grad_covs(X: np.ndarray, weights, means, covs) -> np.ndarray:
    """d log p(X) / d Sigma_k = (1/2) sum_n r_nk (Sigma^-1 d d^T Sigma^-1 - Sigma^-1), d = x_n - mu_k.

    Uses d log det S = S^-1 dS and d (a^T S^-1 a) = -a^T S^-1 dS S^-1 a (chapter 2.12). Shape (K, D, D); the
    result is symmetric, and is the gradient along symmetric perturbations of Sigma_k.
    """
    resp, _ = e_step(X, weights, means, covs)
    K, D = len(weights), X.shape[1]
    out = np.empty((K, D, D))
    for k in range(K):
        Si = np.linalg.inv(covs[k])
        diff = X - means[k]
        Nk = resp[:, k].sum()
        scatter = (resp[:, k, None] * diff).T @ diff
        out[k] = 0.5 * (Si @ scatter @ Si - Nk * Si)
    return out


def grad_weight_logits(X: np.ndarray, weights, means, covs) -> np.ndarray:
    """d log p(X) / d a_k for pi = softmax(a): sum_n (r_nk - pi_k) = N_k - N pi_k."""
    resp, _ = e_step(X, weights, means, covs)
    return resp.sum(axis=0) - len(X) * np.asarray(weights, dtype=float)


# ---------------------------------------------------------------------------
# Covariance types and density-based anomaly detection
# ---------------------------------------------------------------------------

def n_parameters(K: int, D: int, covariance_type: str = "full") -> int:
    """Free parameters of a K-component GMM in D dimensions: weights (K - 1) + means (K D) + covariances.

    full: K D (D + 1) / 2   tied (one shared full matrix): D (D + 1) / 2
    diag: K D               spherical (one variance per component): K
    """
    cov = {"full": K * D * (D + 1) // 2, "tied": D * (D + 1) // 2, "diag": K * D, "spherical": K}[covariance_type]
    return (K - 1) + K * D + cov


def make_gmm_anomaly_data(n_normal: int, n_anomalies: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Normal points from four Gaussian clusters plus anomalies uniform over a wide box. Returns (X, is_anomaly)."""
    rng = np.random.default_rng(seed)
    means = [[0, 0], [4, 1], [1, 5], [6, 6]]
    covs = [[[1, 0.6], [0.6, 1]], [[0.6, -0.3], [-0.3, 0.5]], [[1.5, 0], [0, 0.3]], [[0.4, 0], [0, 0.4]]]
    sizes = (np.array([0.33, 0.25, 0.25, 0.17]) * n_normal).astype(int)
    sizes[0] += n_normal - sizes.sum()
    normal = np.vstack([rng.multivariate_normal(m, c, k) for m, c, k in zip(means, covs, sizes)])
    odd = rng.uniform([-4, -4], [10, 10], (n_anomalies, 2))
    return np.vstack([normal, odd]), np.r_[np.zeros(n_normal, bool), np.ones(n_anomalies, bool)]
