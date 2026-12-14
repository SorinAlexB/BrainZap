"""Gradient boosting from scratch: regression (squared loss) and binary
classification (log-loss).

The weak learner is a depth-limited regression tree. We reuse scikit-learn's
DecisionTreeRegressor for the tree structure (chapter 6.10 builds one from
scratch) so this module can focus on the boosting loop itself.
"""
from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeRegressor


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic function 1 / (1 + exp(-z)), computed without overflow."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def squared_loss(y: np.ndarray, f: np.ndarray) -> float:
    """Mean of 0.5 * (y - f)^2."""
    return float(np.mean(0.5 * (y - f) ** 2))


def log_loss_from_logits(y: np.ndarray, f: np.ndarray) -> float:
    """Mean binary cross-entropy when f is the log-odds of class 1.

    Uses log(1 + e^f) - y*f, which equals -[y log p + (1-y) log(1-p)].
    """
    return float(np.mean(np.logaddexp(0.0, f) - y * f))


class GradientBoostingRegressorScratch:
    """Gradient boosting for regression with squared loss.

    F_0 is the mean of y. Each round fits a tree to the pseudo-residuals
    r = y - F (the negative gradient of 0.5*(y-F)^2) and adds
    learning_rate times its prediction.
    """

    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1,
                 max_depth: int = 3, random_state: int | None = 0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingRegressorScratch":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.init_ = float(np.mean(y))
        f = np.full(len(y), self.init_)
        rng = np.random.RandomState(self.random_state)  # shared by all trees, as in sklearn
        self.trees_: list[DecisionTreeRegressor] = []
        self.train_loss_: list[float] = []
        for m in range(self.n_estimators):
            residual = y - f                      # negative gradient of squared loss
            tree = DecisionTreeRegressor(criterion="squared_error", max_depth=self.max_depth,
                                         random_state=rng)
            tree.fit(X, residual)
            f = f + self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
            self.train_loss_.append(squared_loss(y, f))
        return self

    def staged_predict(self, X: np.ndarray):
        """Yield the prediction after 1, 2, ..., n_estimators trees."""
        X = np.asarray(X, dtype=float)
        f = np.full(len(X), self.init_)
        for tree in self.trees_:
            f = f + self.learning_rate * tree.predict(X)
            yield f.copy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        f = np.full(len(X), self.init_)
        for tree in self.trees_:
            f += self.learning_rate * tree.predict(X)
        return f


class GradientBoostingClassifierScratch:
    """Gradient boosting for binary classification with log-loss.

    The model outputs a log-odds score F(x); p = sigmoid(F). Each round fits a
    tree to the pseudo-residuals r = y - p, then replaces each leaf's value by
    one Newton step, gamma = sum(r) / sum(p * (1 - p)) over the leaf's rows.
    """

    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1,
                 max_depth: int = 3, random_state: int | None = 0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingClassifierScratch":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if not np.all((y == 0) | (y == 1)):
            raise ValueError("labels must be 0 or 1")
        p0 = float(np.mean(y))
        if p0 in (0.0, 1.0):
            raise ValueError("both classes must be present")
        self.init_ = float(np.log(p0 / (1 - p0)))   # log-odds of the base rate
        f = np.full(len(y), self.init_)
        self.trees_: list[DecisionTreeRegressor] = []
        self.leaf_values_: list[dict[int, float]] = []
        rng = np.random.RandomState(self.random_state)  # shared by all trees, as in sklearn
        self.train_loss_: list[float] = []
        for m in range(self.n_estimators):
            p = sigmoid(f)
            residual = y - p                        # negative gradient of log-loss
            tree = DecisionTreeRegressor(criterion="squared_error", max_depth=self.max_depth,
                                         random_state=rng)
            tree.fit(X, residual)
            leaves = tree.apply(X)
            values: dict[int, float] = {}
            for leaf in np.unique(leaves):
                rows = leaves == leaf
                hess = np.sum(p[rows] * (1 - p[rows]))
                values[int(leaf)] = float(np.sum(residual[rows]) / hess) if hess > 1e-150 else 0.0
            f = f + self.learning_rate * np.array([values[int(j)] for j in leaves])
            self.trees_.append(tree)
            self.leaf_values_.append(values)
            self.train_loss_.append(log_loss_from_logits(y, f))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Log-odds of class 1."""
        X = np.asarray(X, dtype=float)
        f = np.full(len(X), self.init_)
        for tree, values in zip(self.trees_, self.leaf_values_):
            leaves = tree.apply(X)
            f += self.learning_rate * np.array([values[int(j)] for j in leaves])
        return f

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = sigmoid(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) > 0).astype(int)
