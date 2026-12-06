"""Reference solutions for the chapter 6.20 exercises.

Exercise 1 (Shapley by hand). f(a, b) = a*b, x = (2, 3), background one row (0, 0).
v(empty) = 0, v({a}) = f(2, 0) = 0, v({b}) = f(0, 3) = 0, v({a, b}) = 6. Each
feature adds 0 when it joins first and 6 when it joins second, so each gets
(0 + 6) / 2 = 3: the product is split equally, and 3 + 3 = 6 = f(x) - v(empty).

Exercise 2 (train versus test). A fully grown tree fits the training noise, so
shuffling a pure-noise column changes its training predictions and the training
loss moves, while on held-out rows the same column is irrelevant. The measured
"importance" of noise on training data is therefore not reliable evidence of use
on new data: held-out importance of a noise feature is near zero.

Exercise 3 (heterogeneity of ICE). Centre every ICE curve at its first grid
point and take the standard deviation across rows at each grid point. If the
effect of the feature is the same for every row (additive model) the curves are
parallel after centring and the spread is zero. An interaction makes the curves
fan out, so the spread is large even when the partial dependence is flat.

Exercise 4 (the weights). For feature j the number of subsets S of the other
d - 1 features with |S| = k is C(d-1, k), each with weight k!(d-k-1)!/d!, and
C(d-1, k) k!(d-k-1)!/d! = 1/d. Summing over k = 0..d-1 gives 1, so the weights
form a probability distribution: the Shapley value is a weighted average of
marginal contributions.

Exercise 5 (group Shapley values). Treat each group of features as one player.
The total is still f(x) - v(empty). For a model with no interactions across groups
(linear, or interactions only inside groups) the value of a group equals the sum
of its members' individual values. An interaction that crosses groups is split
between the groups, which can differ from how the individual values would add up.
"""
from __future__ import annotations

from itertools import combinations
from math import comb, factorial
from typing import Sequence

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from interpret_scratch import (coalition_value, ice_curves, partial_dependence,
                               permutation_importance, shapley_exact, shapley_from_values)


def efficiency_gap(predict, x: np.ndarray, background: np.ndarray) -> float:
    """sum of Shapley values minus (f(x) - mean prediction on the background); should be 0."""
    x = np.asarray(x, dtype=float)
    phi = shapley_exact(predict, x, background)
    return float(phi.sum() - (predict(x[None, :])[0] - np.mean(predict(np.asarray(background, dtype=float)))))


def noise_importance_train_vs_test(seed: int = 0, n: int = 200) -> tuple[float, float]:
    """Permutation importance of a pure-noise column for a fully grown tree, on the
    training rows and on fresh rows. Returns (train, test)."""
    rng = np.random.default_rng(seed)

    def make(m):
        X = rng.uniform(size=(m, 3))               # column 2 is noise
        return X, 5 * X[:, 0] + 3 * X[:, 1] + rng.normal(0, 1, m)

    X_tr, y_tr = make(n)
    X_te, y_te = make(n)
    tree = DecisionTreeRegressor(random_state=0).fit(X_tr, y_tr)
    train, _ = permutation_importance(tree.predict, X_tr, y_tr, n_repeats=20, seed=seed)
    test, _ = permutation_importance(tree.predict, X_te, y_te, n_repeats=20, seed=seed)
    return float(train[2]), float(test[2])


def ice_heterogeneity(predict, X: np.ndarray, feature: int, grid: np.ndarray) -> np.ndarray:
    """Standard deviation across rows of the ICE curves after centring each curve at its first grid point."""
    curves = ice_curves(predict, X, feature, grid)
    centred = curves - curves[:, [0]]
    return centred.std(axis=0)


def shapley_weight_total(d: int) -> float:
    """Sum over all subsets S of the other d - 1 features of |S|!(d-|S|-1)!/d!. Equals 1."""
    return sum(comb(d - 1, k) * factorial(k) * factorial(d - k - 1) / factorial(d) for k in range(d))


def group_shapley(predict, x: np.ndarray, background: np.ndarray,
                  groups: Sequence[Sequence[int]]) -> np.ndarray:
    """Shapley values with each group of features as a single player."""
    x = np.asarray(x, dtype=float)
    background = np.asarray(background, dtype=float)
    g = len(groups)
    v = {}
    for k in range(g + 1):
        for s in combinations(range(g), k):
            cols = [c for i in s for c in groups[i]]
            v[frozenset(s)] = coalition_value(predict, x, background, cols)
    return shapley_from_values(v, g)


def ig_numeric(f_grad, x, baseline, steps=100):
    """Exercise 6: midpoint Riemann sum of the gradient along the path, times (x - baseline)."""
    import numpy as np

    x, baseline = np.asarray(x, dtype=float), np.asarray(baseline, dtype=float)
    alphas = (np.arange(steps) + 0.5) / steps
    grads = np.array([f_grad(baseline + a * (x - baseline)) for a in alphas])
    return (x - baseline) * grads.mean(axis=0)
