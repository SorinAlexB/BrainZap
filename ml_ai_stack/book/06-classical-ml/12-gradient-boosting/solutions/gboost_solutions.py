"""Reference solutions for the chapter 6.12 exercises.

Exercise 1 (derive). For L(y, F) = |y - F| the derivative is -sign(y - F)
(undefined at y = F, where any value in [-1, 1] is a subgradient), so the
pseudo-residual is r = sign(y - F). The best constant minimizes sum |y_i - c|,
which is the median of y. The best leaf value is the median of the ordinary
residuals y_i - F_i in that leaf. A gross outlier contributes only +1 or -1 to
the pseudo-residuals no matter how far away it is, which is why the absolute
loss is robust and the squared loss (residual grows with the error) is not.

Exercise 2 (explain). With learning rate 1 and stumps on the six-point example
the first stump already removes the between-group gap entirely
(F becomes 2, 2, 2, 11, 11, 11, SSE = 4). Shrinkage keeps every tree from
fully committing, so later trees can correct earlier ones; the price is more
rounds. Depth-1 trees give a model that is a sum of one-feature functions
(no interactions); depth-d trees allow interactions among up to d features.

Exercise 5 (explain). In the README, lr = 1 reaches its best validation RMSE
early and then rises; that rise is overfitting, and early stopping with
patience returns the number of trees at the minimum.
"""
from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from gboost_scratch import sigmoid


def newton_leaf_value(y: np.ndarray, f: np.ndarray) -> float:
    """One Newton step for the log-loss leaf value: sum(y - p) / sum(p(1 - p))."""
    p = sigmoid(np.asarray(f, dtype=float))
    y = np.asarray(y, dtype=float)
    h = np.sum(p * (1 - p))
    return float(np.sum(y - p) / h) if h > 1e-150 else 0.0


class GradientBoostingAbsoluteScratch:
    """Gradient boosting with absolute loss |y - F| (least absolute deviation).

    F_0 = median(y). Each tree is fit to sign(y - F); each leaf is then set to
    the median of the ordinary residuals y - F of the rows in that leaf.
    For an even number of rows we take the lower middle value
    (NumPy's "inverted_cdf" percentile), the same choice scikit-learn makes,
    so the two implementations agree exactly.
    """

    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1,
                 max_depth: int = 3, random_state: int | None = 0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingAbsoluteScratch":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.init_ = float(np.median(y))
        f = np.full(len(y), self.init_)
        rng = np.random.RandomState(self.random_state)
        self.trees_, self.leaf_values_ = [], []
        for _ in range(self.n_estimators):
            pseudo = np.sign(y - f)
            tree = DecisionTreeRegressor(criterion="squared_error", max_depth=self.max_depth,
                                         random_state=rng).fit(X, pseudo)
            leaves = tree.apply(X)
            values = {int(j): float(np.percentile(y[leaves == j] - f[leaves == j], 50, method="inverted_cdf")) for j in np.unique(leaves)}
            f = f + self.learning_rate * np.array([values[int(j)] for j in leaves])
            self.trees_.append(tree)
            self.leaf_values_.append(values)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        f = np.full(len(X), self.init_)
        for tree, values in zip(self.trees_, self.leaf_values_):
            f += self.learning_rate * np.array([values[int(j)] for j in tree.apply(X)])
        return f


def early_stopping_rounds(val_losses: list[float], patience: int) -> int:
    """Number of trees (1-based) to keep, scanning the validation curve in order
    and stopping after `patience` consecutive rounds without a new minimum."""
    if len(val_losses) == 0:
        raise ValueError("empty validation curve")
    best_i, best, waited = 0, val_losses[0], 0
    for i in range(1, len(val_losses)):
        if val_losses[i] < best:
            best_i, best, waited = i, val_losses[i], 0
        else:
            waited += 1
            if waited >= patience:
                break
    return best_i + 1
