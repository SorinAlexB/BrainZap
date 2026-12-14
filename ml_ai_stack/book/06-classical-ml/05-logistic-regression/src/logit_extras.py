"""Why not linear regression, confounding, and baseline-category coding (chapter 6.5 extensions)."""
from __future__ import annotations

import numpy as np


def ols_scores(X, y) -> tuple[np.ndarray, np.ndarray]:
    """Least squares of a 0/1 (or numeric) target on X with an intercept; returns (fitted values, weights without intercept)."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    A = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    return A @ b, b[1:]


def coded_class_predictions(X, y, codes) -> np.ndarray:
    """Regress the numeric code of each class on X, then predict the class whose code is nearest to the fitted value."""
    codes = np.asarray(codes, dtype=float)
    fitted, _ = ols_scores(X, codes[np.asarray(y)])
    return np.argmin(np.abs(fitted[:, None] - codes[None, :]), axis=1)


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def confounded_data(n: int = 4000, seed: int = 0, effect_g: float = -0.8, effect_x: float = 1.5):
    """Group g (0/1) with a higher risk score x in group 1; at a fixed x the group-1 outcome is LESS likely.

    P(y = 1) = sigmoid(-1 + effect_x * x + effect_g * g), x ~ N(0, 1) in group 0 and N(1.5, 1) in group 1.
    """
    rng = np.random.default_rng(seed)
    g = (rng.random(n) < 0.5).astype(float)
    x = rng.normal(1.5 * g, 1.0)
    p = 1 / (1 + np.exp(-(-1 + effect_x * x + effect_g * g)))
    return g, x, (rng.random(n) < p).astype(int)


def to_baseline_coding(coef, intercept, baseline: int = 0) -> np.ndarray:
    """Convert softmax weights (one row per class) to baseline-category coding.

    Returns a (p + 1, K - 1) array: column j holds (intercept, weights) of class k_j minus those of the
    baseline class, for the classes other than the baseline in increasing order. This is the layout of
    statsmodels' MNLogit params with class `baseline` as the reference.
    """
    coef, intercept = np.asarray(coef, dtype=float), np.asarray(intercept, dtype=float)
    K = coef.shape[0]
    full = np.column_stack([intercept, coef])                 # (K, p + 1)
    others = [k for k in range(K) if k != baseline]
    return (full[others] - full[baseline]).T


def probs_from_baseline(X, params, baseline: int = 0) -> np.ndarray:
    """Class probabilities from baseline-category parameters: exp(z_k) / (1 + sum_j exp(z_j)), z_baseline = 0."""
    X = np.asarray(X, dtype=float)
    z = np.column_stack([np.ones(len(X)), X]) @ params          # (n, K - 1)
    K = params.shape[1] + 1
    full = np.zeros((len(X), K))
    others = [k for k in range(K) if k != baseline]
    full[:, others] = z
    full -= full.max(axis=1, keepdims=True)
    e = np.exp(full)
    return e / e.sum(axis=1, keepdims=True)
