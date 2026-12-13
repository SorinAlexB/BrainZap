"""Reference solutions for the chapter 6.11 exercises.

Exercise 1 (bootstrap arithmetic). Row i is missed by one draw with probability
1 - 1/n, so by all n draws with probability (1 - 1/n)^n. By linearity of
expectation the expected number of distinct rows is n * (1 - (1 - 1/n)^n), a
fraction that tends to 1 - 1/e = 0.632. Across B trees the number of trees for
which a row is OOB is Binomial(B, (1 - 1/n)^n), with mean about 0.368 B. The
probability that a row is in-bag for ALL B trees is (1 - 0.368)^B, about
0.632^B: for n = 400 and B = 10 that is 0.0103, for B = 30 about 1e-6, for B = 100 about 1e-20, so with a few
dozen trees every row has an OOB prediction.

Exercise 2 (variance floor). Var = rho*s2 + (1 - rho)*s2/B. It is at most
(1 + eps) times its floor rho*s2 exactly when (1 - rho)/B <= eps*rho, that is
B >= (1 - rho) / (eps * rho). For rho = 0.4 and eps = 0.1 that is 15 trees; for
rho = 0.05 it is 190. Lower correlation means more trees are useful, but the
floor itself is already small.

Exercise 4 (hard vs soft voting). Soft voting averages class probabilities and
takes the argmax; hard voting takes the class most trees vote for. They can
differ when a few trees are very confident against many trees that are only
mildly in favour. For fully grown trees (leaves are nearly pure) the two almost
always agree, because each tree's probabilities are close to a one-hot vote.

Exercise 5 (OOB permutation importance). For each tree, take its OOB rows,
record its accuracy, permute one feature among those rows, record the accuracy
again; the drop, averaged over trees, is the feature's importance. A feature the
tree never uses cannot change its predictions, so noise features score near 0.
Unlike MDI it uses rows the tree did not train on. Chapter 6.20 builds the
held-out-set version that works for any model.
"""
from __future__ import annotations

import numpy as np

from forest_scratch import RandomForestScratch


def expected_distinct_rows(n: int) -> float:
    """Exercise 1: expected number of distinct rows in a bootstrap sample of size n."""
    return n * (1.0 - (1.0 - 1.0 / n) ** n)


def prob_never_oob(n: int, B: int) -> float:
    """Exercise 1: probability that a row is in-bag for all B trees."""
    return (1.0 - (1.0 - 1.0 / n) ** n) ** B


def trees_for_variance_floor(rho: float, eps: float) -> int:
    """Exercise 2: smallest B with Var(average of B trees) <= (1 + eps) * rho * sigma^2."""
    if not 0 < rho < 1 or eps <= 0:
        raise ValueError("need 0 < rho < 1 and eps > 0")
    return int(np.ceil((1.0 - rho) / (eps * rho) - 1e-12))


def simulate_average_variance(sigma2: float, rho: float, B: int, n_sims: int = 20000,
                              seed: int = 0) -> float:
    """Exercise 3: variance of the mean of B equicorrelated variables, by simulation.
    Variable b is sqrt(rho) * z + sqrt(1 - rho) * e_b, scaled by sigma, with z and e_b
    independent standard normals: variance sigma2, pairwise correlation rho."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_sims, 1))
    e = rng.standard_normal((n_sims, B))
    x = np.sqrt(sigma2) * (np.sqrt(rho) * z + np.sqrt(1.0 - rho) * e)
    return float(x.mean(axis=1).var())


def hard_vote_predict(forest: RandomForestScratch, X) -> np.ndarray:
    """Exercise 4: each tree votes for its most probable class; the forest predicts
    the class with the most votes (ties go to the lower class index)."""
    votes = forest.tree_predictions(X).argmax(axis=2)             # (B, n)
    K = len(forest.classes_)
    counts = np.stack([(votes == k).sum(axis=0) for k in range(K)], axis=1)
    return forest.classes_[counts.argmax(axis=1)]


def oob_permutation_importance(forest: RandomForestScratch, X, seed: int = 0) -> np.ndarray:
    """Exercise 5: Breiman's permutation importance for a classification forest,
    computed per tree on its OOB rows and averaged over trees."""
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    rng = np.random.default_rng(seed)
    drops = np.zeros((len(forest.trees_), p))
    for b, (tree, idx) in enumerate(zip(forest.trees_, forest.samples_)):
        oob = np.setdiff1d(np.arange(n), idx)
        if len(oob) < 2:
            continue
        base = np.mean(tree.predict_value(X[oob]).argmax(axis=1) == forest.y_[oob])
        for j in range(p):
            Xp = X[oob].copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            acc = np.mean(tree.predict_value(Xp).argmax(axis=1) == forest.y_[oob])
            drops[b, j] = base - acc
    return drops.mean(axis=0)
