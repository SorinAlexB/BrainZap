"""Linear and quadratic discriminant analysis from scratch (chapter 6.23).

Generative classifiers: model x | y = k as Gaussian, then apply Bayes' rule.
LDA shares one covariance across classes (linear boundaries); QDA gives each class its own (quadratic ones).
Fisher's criterion reaches the same linear directions from a variance-ratio argument, without assuming Gaussians.

The chapter is built so that further generative or margin-based classifiers from the Introduction to
Statistical Learning (regularized and diagonal variants, comparisons with logistic regression and naive Bayes)
can be added as new functions here and new steps in the README.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass
class DiscriminantModel:
    classes: np.ndarray
    priors: np.ndarray
    means: np.ndarray                 # (K, p)
    covariances: np.ndarray           # (p, p) for LDA, (K, p, p) for QDA
    kind: str                         # "lda" or "qda"


def _class_stats(X, y):
    classes = np.unique(y)
    n = len(y)
    priors = np.array([(y == c).mean() for c in classes])
    means = np.array([X[y == c].mean(axis=0) for c in classes])
    return classes, n, priors, means


def lda_fit(X, y, unbiased: bool = True) -> DiscriminantModel:
    """Class priors, class means and the pooled within-class covariance.

    The textbook estimate divides by n - K (unbiased=True). scikit-learn divides by n (the maximum-likelihood
    estimate); pass unbiased=False to match it exactly. The two differ by the factor n / (n - K).
    """
    X, y = np.asarray(X, float), np.asarray(y)
    classes, n, priors, means = _class_stats(X, y)
    resid = X - means[np.searchsorted(classes, y)]
    cov = resid.T @ resid / ((n - len(classes)) if unbiased else n)
    return DiscriminantModel(classes, priors, means, cov, "lda")


def qda_fit(X, y, unbiased: bool = True) -> DiscriminantModel:
    """Same, but a separate covariance for every class (divisor n_k - 1, or n_k when unbiased=False as in scikit-learn)."""
    X, y = np.asarray(X, float), np.asarray(y)
    classes, n, priors, means = _class_stats(X, y)
    covs = np.array([np.cov(X[y == c], rowvar=False, ddof=1 if unbiased else 0) for c in classes])
    return DiscriminantModel(classes, priors, means, covs, "qda")


def discriminant_scores(model: DiscriminantModel, X) -> np.ndarray:
    """delta_k(x) for every row and class: the log of prior times density, up to a term shared by all classes.

    LDA: x' S^-1 mu_k - 0.5 mu_k' S^-1 mu_k + log pi_k.
    QDA: -0.5 log|S_k| - 0.5 (x - mu_k)' S_k^-1 (x - mu_k) + log pi_k.
    """
    X = np.asarray(X, float)
    K = len(model.classes)
    out = np.zeros((len(X), K))
    if model.kind == "lda":
        W = np.linalg.solve(model.covariances, model.means.T)                 # S^-1 mu_k, shape (p, K)
        out = X @ W - 0.5 * np.sum(model.means.T * W, axis=0) + np.log(model.priors)
    else:
        for k in range(K):
            S = model.covariances[k]
            d = X - model.means[k]
            _, logdet = np.linalg.slogdet(S)
            out[:, k] = -0.5 * logdet - 0.5 * np.sum(d * np.linalg.solve(S, d.T).T, axis=1) + np.log(model.priors[k])
    return out


def predict_proba(model: DiscriminantModel, X) -> np.ndarray:
    """Posterior class probabilities: the softmax of the discriminant scores (Bayes' rule)."""
    s = discriminant_scores(model, X)
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def predict(model: DiscriminantModel, X) -> np.ndarray:
    return model.classes[np.argmax(discriminant_scores(model, X), axis=1)]


# ----------------------------------------------------------------- Fisher
def scatter_matrices(X, y) -> tuple[np.ndarray, np.ndarray]:
    """Within-class scatter S_W = sum_k sum_i (x - mu_k)(x - mu_k)' and between-class S_B = sum_k n_k (mu_k - mu)(mu_k - mu)'."""
    X, y = np.asarray(X, float), np.asarray(y)
    classes = np.unique(y)
    mu = X.mean(axis=0)
    p = X.shape[1]
    SW, SB = np.zeros((p, p)), np.zeros((p, p))
    for c in classes:
        Xc = X[y == c]
        mc = Xc.mean(axis=0)
        SW += (Xc - mc).T @ (Xc - mc)
        SB += len(Xc) * np.outer(mc - mu, mc - mu)
    return SW, SB


def fisher_ratio(w, X, y) -> float:
    """Between-class over within-class variance of the projection X @ w: (w' S_B w) / (w' S_W w)."""
    SW, SB = scatter_matrices(X, y)
    w = np.asarray(w, float)
    return float(w @ SB @ w / (w @ SW @ w))


def fisher_direction_two_class(X, y) -> np.ndarray:
    """w proportional to S_W^-1 (mu_1 - mu_0), scaled to unit length: the maximiser of the Fisher ratio."""
    X, y = np.asarray(X, float), np.asarray(y)
    classes = np.unique(y)
    SW, _ = scatter_matrices(X, y)
    d = X[y == classes[1]].mean(axis=0) - X[y == classes[0]].mean(axis=0)
    w = np.linalg.solve(SW, d)
    return w / np.linalg.norm(w)


def fisher_directions(X, y, n_components: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Top discriminant directions: the generalized eigenvectors of S_B v = lambda S_W v (at most K - 1 are nonzero).

    Returns (eigenvalues, directions as columns), largest eigenvalue first; each direction has w' S_W w = 1.
    """
    SW, SB = scatter_matrices(X, y)
    vals, vecs = eigh(SB, SW)
    order = np.argsort(vals)[::-1]
    m = n_components or (len(np.unique(y)) - 1)
    return vals[order][:m], vecs[:, order][:, :m]


# --------------------------------------------------------------- data helpers
def make_two_gaussians(n: int = 400, sep: float = 2.0, cov_ratio: float = 1.0, p: int = 2, seed: int = 0):
    """Two Gaussian classes. cov_ratio = 1 gives a shared covariance; otherwise class 1 has a rotated, scaled one.

    The covariance of class 0 is [[1, 0.6], [0.6, 1]] in the first two coordinates (identity elsewhere).
    """
    rng = np.random.default_rng(seed)
    base = np.eye(p)
    base[:2, :2] = [[1.0, 0.6], [0.6, 1.0]]
    other = base.copy()
    if cov_ratio != 1.0:
        other[:2, :2] = [[1.0, -0.6], [-0.6, 1.0]]
        other = other * cov_ratio
    y = rng.integers(0, 2, n)
    mu1 = np.zeros(p)
    mu1[0] = sep
    X = np.where(y[:, None] == 0, rng.multivariate_normal(np.zeros(p), base, n), rng.multivariate_normal(mu1, other, n))
    return X, y


def grid_points(X, n: int = 60, margin: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A regular grid over the first two columns of X: (flattened grid points (n*n, 2), xs, ys)."""
    xs = np.linspace(X[:, 0].min() - margin, X[:, 0].max() + margin, n)
    ys = np.linspace(X[:, 1].min() - margin, X[:, 1].max() + margin, n)
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()]), xs, ys


def agreement(pred_a, pred_b) -> float:
    return float(np.mean(np.asarray(pred_a) == np.asarray(pred_b)))


def ascii_regions(pred_grid, n: int, symbols: str = ".#", step: int = 3) -> str:
    """Tiny text picture of a prediction grid (rows from top = largest y)."""
    G = np.asarray(pred_grid).reshape(n, n)[::-1]
    return "\n".join("".join(symbols[int(v)] for v in row[::step]) for row in G[::step * 2])
