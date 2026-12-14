"""Estimators and DAG checks for chapter 3.15 (Causal inference)."""
from __future__ import annotations

from itertools import chain

import networkx as nx
import numpy as np


# ---------------------------------------------------------------- adjustment with tables

def backdoor_adjusted_rate(successes: dict, totals: dict, treatment) -> float:
    """P(Y = 1 | do(T = treatment)) = sum_z P(Y = 1 | T = treatment, Z = z) P(Z = z).

    successes[(t, z)] and totals[(t, z)] are counts for treatment t in stratum z.
    """
    strata = sorted({z for (_, z) in totals})
    n = sum(totals.values())
    out = 0.0
    for z in strata:
        p_z = sum(totals[(t, zz)] for (t, zz) in totals if zz == z) / n
        out += successes[(treatment, z)] / totals[(treatment, z)] * p_z
    return out


# ---------------------------------------------------------------- estimators on unit-level data

def naive_difference(t, y) -> float:
    """E[Y | T = 1] - E[Y | T = 0]: association, not causation."""
    t, y = np.asarray(t, dtype=bool), np.asarray(y, dtype=float)
    return float(y[t].mean() - y[~t].mean())


def stratified_ate(t, y, z) -> float:
    """Average over strata of a discrete confounder z of the within-stratum difference, weighted by P(z)."""
    t, y, z = np.asarray(t, dtype=bool), np.asarray(y, dtype=float), np.asarray(z)
    ate = 0.0
    for v in np.unique(z):
        s = z == v
        if t[s].all() or (~t[s]).all():
            raise ValueError(f"no overlap in stratum {v!r}: positivity fails")
        ate += s.mean() * (y[s & t].mean() - y[s & ~t].mean())
    return float(ate)


def regression_adjusted_ate(t, y, X) -> float:
    """Coefficient on t in a least-squares fit of y on [1, t, X] (valid if the outcome model is linear)."""
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float).reshape(len(t), -1)
    D = np.column_stack([np.ones(len(t)), t, X])
    return float(np.linalg.lstsq(D, y, rcond=None)[0][1])


def fit_propensity(X, t, iters: int = 50) -> np.ndarray:
    """Logistic regression of t on [1, X] by Newton's method; returns fitted P(T = 1 | X)."""
    X = np.asarray(X, dtype=float).reshape(len(t), -1)
    D = np.column_stack([np.ones(len(X)), X])
    t = np.asarray(t, dtype=float)
    w = np.zeros(D.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(D @ w)))
        grad = D.T @ (t - p)
        hess = D.T @ (D * (p * (1 - p))[:, None])
        step = np.linalg.solve(hess, grad)
        w += step
        if np.abs(step).max() < 1e-10:
            break
    return 1 / (1 + np.exp(-(D @ w)))


def ipw_ate(t, y, e, normalized: bool = True) -> float:
    """Inverse probability weighting estimate of the ATE from propensity scores e = P(T = 1 | X).

    normalized=False is the Horvitz-Thompson form mean(T Y / e) - mean((1 - T) Y / (1 - e));
    normalized=True (Hajek) divides each weighted sum by the sum of its weights.
    """
    t, y, e = np.asarray(t, dtype=float), np.asarray(y, dtype=float), np.asarray(e, dtype=float)
    w1, w0 = t / e, (1 - t) / (1 - e)
    if normalized:
        return float((w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum())
    return float((w1 * y).mean() - (w0 * y).mean())


def diff_in_diff(treat_pre, treat_post, ctrl_pre, ctrl_post) -> float:
    """(treated after - treated before) - (control after - control before), using group means."""
    m = lambda a: float(np.mean(a))
    return (m(treat_post) - m(treat_pre)) - (m(ctrl_post) - m(ctrl_pre))


# ---------------------------------------------------------------- DAG utilities

def backdoor_paths(G: nx.DiGraph, t, y) -> list[list]:
    """All paths from t to y in the skeleton of G whose first edge points INTO t."""
    U = G.to_undirected()
    paths = []
    for p in nx.all_simple_paths(U, t, y):
        if G.has_edge(p[1], t):
            paths.append(p)
    return paths


def is_valid_backdoor_set(G: nx.DiGraph, t, y, Z) -> bool:
    """Pearl's backdoor criterion: Z has no descendant of t, and Z blocks every backdoor path.

    The second condition is checked as d-separation of t and y given Z in the graph
    with t's outgoing edges removed.
    """
    Z = set(Z)
    if Z & (nx.descendants(G, t) | {t, y}):
        return False
    G_back = G.copy()
    G_back.remove_edges_from(list(G.out_edges(t)))
    return nx.is_d_separator(G_back, {t}, {y}, Z)


def all_valid_backdoor_sets(G: nx.DiGraph, t, y) -> list[set]:
    """Every subset of the other nodes that satisfies the backdoor criterion (small graphs only)."""
    from itertools import combinations
    others = [n for n in G.nodes if n not in (t, y)]
    subsets = chain.from_iterable(combinations(others, k) for k in range(len(others) + 1))
    return [set(s) for s in subsets if is_valid_backdoor_set(G, t, y, s)]
