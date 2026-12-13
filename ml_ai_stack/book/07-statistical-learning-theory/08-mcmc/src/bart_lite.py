"""A small Bayesian additive regression trees sampler for one input variable.

Each tree has depth at most 2: a root cut, plus an optional cut inside each side. Leaf values
get a Gaussian prior and are integrated out analytically when a tree is judged, so a
Metropolis-Hastings step on the tree structure uses the marginal likelihood of the partial
residual. This follows the structure of Chipman, George and McCulloch (2010) but uses a much
simpler tree prior and proposal (see the README of 7.8).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

N_LEAVES = 5          # root cut None -> leaf 0; otherwise leaves 1-2 (left side) and 3-4 (right side)


def leaf_ids(x: np.ndarray, tree: tuple) -> np.ndarray:
    """Leaf index of every x. tree = (root, left_cut, right_cut); None means no split there."""
    root, lc, rc = tree
    if root is None:
        return np.zeros(x.size, dtype=int)
    left = x <= root
    inner_left = np.zeros(x.size, dtype=int) if lc is None else (x > lc).astype(int)
    inner_right = np.zeros(x.size, dtype=int) if rc is None else (x > rc).astype(int)
    return np.where(left, 1 + inner_left, 3 + inner_right)


def log_marginal(resid: np.ndarray, ids: np.ndarray, sigma2: float, tau2: float) -> float:
    """log p(resid | tree) up to a constant, with each leaf value ~ N(0, tau2) integrated out."""
    n = np.bincount(ids, minlength=N_LEAVES)
    s = np.bincount(ids, weights=resid, minlength=N_LEAVES)
    return float(np.sum(-0.5 * np.log1p(n * tau2 / sigma2)
                        + 0.5 * tau2 * s ** 2 / (sigma2 * (sigma2 + n * tau2))))


def log_tree_prior(tree: tuple, n_grid: int, alpha: float = 0.95, beta: float = 2.0) -> float:
    """Each slot splits with probability alpha (1 + depth)^-beta, then picks a cut uniformly."""
    lp = 0.0
    for cut, depth in zip(tree, (0, 1, 1)):
        p = alpha * (1 + depth) ** -beta
        lp += np.log(1 - p) if cut is None else np.log(p / n_grid)
    return lp


def bart_fit(x, y, x_test, n_trees=20, n_iter=600, n_grid=25, seed=0, nu=3.0, q=0.9, k=2.0):
    """Sample from the posterior. Returns train and test predictions per iteration, and sigma."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    x_test = np.asarray(x_test, float)
    y_mean, y_rng = y.mean(), y.max() - y.min()
    z = (y - y_mean) / y_rng                                  # response scaled to width 1
    tau2 = (0.5 / (k * np.sqrt(n_trees))) ** 2                # prior sd of a leaf value
    grid = np.quantile(x, np.linspace(0.05, 0.95, n_grid))
    s0 = np.std(z - np.polyval(np.polyfit(x, z, 1), x))       # rough noise level from a line
    lam = s0 ** 2 * stats.chi2.ppf(1 - q, nu) / nu            # inverse-gamma scale so P(sigma < s0) = q
    sigma2 = s0 ** 2
    trees = [(None, None, None) for _ in range(n_trees)]
    vals = np.zeros((n_trees, N_LEAVES))
    fit = np.zeros((n_trees, x.size))
    out_tr, out_te, out_sig = [], [], []
    for it in range(n_iter):
        for j in range(n_trees):
            resid = z - fit.sum(axis=0) + fit[j]              # partial residual without tree j
            ids = leaf_ids(x, trees[j])
            cur = log_marginal(resid, ids, sigma2, tau2) + log_tree_prior(trees[j], n_grid)
            slot = rng.integers(3)                            # re-draw one slot: None or a random cut
            new_cut = None if rng.uniform() < 0.3 else grid[rng.integers(n_grid)]
            prop = tuple(new_cut if i == slot else c for i, c in enumerate(trees[j]))
            ids_p = leaf_ids(x, prop)
            new = log_marginal(resid, ids_p, sigma2, tau2) + log_tree_prior(prop, n_grid)
            # proposal prob of a new value is 0.3 for None and 0.7/n_grid for a cut: correct for it
            q_fwd = np.log(0.3) if new_cut is None else np.log(0.7 / n_grid)
            old_cut = trees[j][slot]
            q_rev = np.log(0.3) if old_cut is None else np.log(0.7 / n_grid)
            if np.log(rng.uniform()) < new - cur + q_rev - q_fwd:
                trees[j], ids = prop, ids_p
            n = np.bincount(ids, minlength=N_LEAVES)
            s = np.bincount(ids, weights=resid, minlength=N_LEAVES)
            prec = n / sigma2 + 1 / tau2                      # conjugate Gaussian update of the leaf values
            vals[j] = s / sigma2 / prec + rng.standard_normal(N_LEAVES) / np.sqrt(prec)
            fit[j] = vals[j][ids]
        rss = np.sum((z - fit.sum(axis=0)) ** 2)
        sigma2 = (nu * lam + rss) / stats.chi2.rvs(nu + x.size, random_state=rng)
        pred_te = sum(vals[j][leaf_ids(x_test, trees[j])] for j in range(n_trees))
        out_tr.append(fit.sum(axis=0) * y_rng + y_mean)
        out_te.append(pred_te * y_rng + y_mean)
        out_sig.append(np.sqrt(sigma2) * y_rng)
    return np.array(out_tr), np.array(out_te), np.array(out_sig)


def stump_test_mse(x, y, x_test, y_test, n_grid=50):
    """Best single stump (one cut, constant on each side) chosen by training error."""
    best = None
    for c in np.quantile(x, np.linspace(0.02, 0.98, n_grid)):
        a, b = y[x <= c].mean(), y[x > c].mean()
        rss = np.sum((y - np.where(x <= c, a, b)) ** 2)
        if best is None or rss < best[0]:
            best = (rss, c, a, b)
    _, c, a, b = best
    return float(np.mean((y_test - np.where(x_test <= c, a, b)) ** 2))
