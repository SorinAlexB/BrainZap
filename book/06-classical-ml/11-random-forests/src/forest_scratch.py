"""Bagging and random forests from scratch (Breiman 1996, 2001).

Contains a compact CART tree that can draw a random subset of features at every
split (chapter 6.10 explains the tree itself), bootstrap sampling, a forest
that averages its trees, out-of-bag (OOB) predictions, and the error
decomposition behind "averaging correlated trees".
"""
from __future__ import annotations

import numpy as np


# ---- a small CART tree with per-split feature sampling -------------------

class RandomizedTree:
    """CART tree (Gini for classification, squared error for regression) that
    considers only `max_features` randomly chosen features at each split
    (more only if none of them allows a valid split).

    Nodes are stored in flat arrays: feature[i] == -1 marks a leaf, and
    value[i] holds the class proportions or the mean target of node i.
    """

    def __init__(self, task: str = "classification", max_features: int | None = None,
                 max_depth: int | None = None, min_samples_leaf: int = 1,
                 rng: np.random.Generator | None = None):
        self.task = task
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def _node_value(self, y: np.ndarray) -> tuple[np.ndarray, float]:
        if self.task == "classification":
            p = np.bincount(y, minlength=self.n_classes) / len(y)
            return p, 1.0 - float(p @ p)
        return np.array([y.mean()]), float(y.var())

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        n, p = X.shape
        k = p if self.max_features is None else self.max_features
        best = None
        n_left = np.arange(1, n)
        n_right = n - n_left
        # Draw features in random order. Like scikit-learn, keep drawing past k
        # until at least one valid split has been found.
        for tried, f in enumerate(self.rng.permutation(p)):
            if tried >= k and best is not None:
                break
            order = np.argsort(X[:, f], kind="stable")
            xs = X[order, f]
            if self.task == "classification":
                # class counts left of each of the n - 1 cut positions, and right of them
                left = np.cumsum(np.eye(self.n_classes)[y[order]], axis=0)[:-1]
                right = np.bincount(y, minlength=self.n_classes) - left
                gl = 1.0 - ((left / n_left[:, None]) ** 2).sum(1)
                gr = 1.0 - ((right / n_right[:, None]) ** 2).sum(1)
                child = (n_left * gl + n_right * gr) / n
            else:
                ys = y[order]
                s, s2 = np.cumsum(ys), np.cumsum(ys ** 2)
                sl, s2l = s[:-1], s2[:-1]
                sr, s2r = s[-1] - sl, s2[-1] - s2l
                child = ((s2l - sl ** 2 / n_left) + (s2r - sr ** 2 / n_right)) / n
            valid = ((xs[1:] > xs[:-1] + 1e-7) & (n_left >= self.min_samples_leaf)
                     & (n_right >= self.min_samples_leaf))
            if not valid.any():
                continue
            cand = np.where(valid, child, np.inf)
            i = int(np.argmin(cand))
            if best is None or cand[i] < best[2]:
                best = (int(f), xs[i] / 2.0 + xs[i + 1] / 2.0, float(cand[i]))
        return best

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int | None = None) -> "RandomizedTree":
        X = np.asarray(X, dtype=float)
        if self.task == "classification":
            y = np.asarray(y, dtype=int)
            self.n_classes = int(n_classes if n_classes is not None else y.max() + 1)
        else:
            y = np.asarray(y, dtype=float)
        self.n_features_in_ = X.shape[1]
        feature, threshold, left, right, value, n_node, impurity = [], [], [], [], [], [], []

        def grow(idx: np.ndarray, depth: int) -> int:
            node = len(feature)
            v, imp = self._node_value(y[idx])
            feature.append(-1); threshold.append(np.nan); left.append(-1); right.append(-1)
            value.append(v); n_node.append(len(idx)); impurity.append(imp)
            if (imp <= 1e-12 or len(idx) < 2 * self.min_samples_leaf
                    or (self.max_depth is not None and depth >= self.max_depth)):
                return node
            split = self._best_split(X[idx], y[idx])
            if split is None:
                return node
            f, t, _ = split
            go_left = X[idx, f] <= t
            feature[node], threshold[node] = f, t
            left[node] = grow(idx[go_left], depth + 1)
            right[node] = grow(idx[~go_left], depth + 1)
            return node

        grow(np.arange(len(y)), 0)
        self.feature = np.array(feature)
        self.threshold = np.array(threshold)
        self.left, self.right = np.array(left), np.array(right)
        self.value = np.array(value)
        self.n_node = np.array(n_node)
        self.impurity = np.array(impurity)
        return self

    def apply(self, X: np.ndarray) -> np.ndarray:
        """Index of the leaf each row of X lands in."""
        X = np.asarray(X, dtype=float)
        node = np.zeros(len(X), dtype=int)
        active = self.feature[node] >= 0
        while active.any():
            i = np.where(active)[0]
            f = self.feature[node[i]]
            go_left = X[i, f] <= self.threshold[node[i]]
            node[i] = np.where(go_left, self.left[node[i]], self.right[node[i]])
            active = self.feature[node] >= 0
        return node

    def predict_value(self, X: np.ndarray) -> np.ndarray:
        """Class proportions (n, K) or regression means (n,) of the leaves."""
        v = self.value[self.apply(X)]
        return v if self.task == "classification" else v[:, 0]

    def impurity_decreases(self) -> np.ndarray:
        """Unnormalized MDI per feature: sum of n_t*I_t - n_L*I_L - n_R*I_R over splits."""
        out = np.zeros(self.n_features_in_)
        for i in np.where(self.feature >= 0)[0]:
            L, R = self.left[i], self.right[i]
            out[self.feature[i]] += (self.n_node[i] * self.impurity[i] - self.n_node[L] * self.impurity[L]
                                     - self.n_node[R] * self.impurity[R])
        return out


# ---- bootstrap, bagging, random forest -----------------------------------

def bootstrap_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    """n row indices drawn uniformly with replacement."""
    return rng.integers(0, n, n)


def expected_oob_fraction(n: int) -> float:
    """Probability that a given row is absent from a bootstrap sample of size n: (1 - 1/n)^n."""
    return (1.0 - 1.0 / n) ** n


def resolve_max_features(max_features, p: int) -> int:
    """Number of features tried per split: an int, a fraction of p, "sqrt", "log2" or None (all)."""
    if max_features is None:
        return p
    if max_features == "sqrt":
        return max(1, int(np.sqrt(p)))
    if max_features == "log2":
        return max(1, int(np.log2(p)))
    if isinstance(max_features, float):
        return max(1, int(max_features * p))
    return int(max_features)


class RandomForestScratch:
    """Random forest: each tree is fit on a bootstrap sample and tries
    max_features random features per split. With max_features=None it is
    plain bagging of CART trees. Classification averages the trees' class
    probabilities (soft voting), regression averages their predictions."""

    def __init__(self, n_estimators: int = 100, task: str = "classification",
                 max_features="sqrt", max_depth: int | None = None, min_samples_leaf: int = 1,
                 bootstrap: bool = True, seed: int = 0):
        self.n_estimators = n_estimators
        self.task = task
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.bootstrap = bootstrap
        self.seed = seed

    def fit(self, X, y) -> "RandomForestScratch":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n, p = X.shape
        if self.task == "classification":
            self.classes_, y = np.unique(y, return_inverse=True)
        self.y_ = y
        k = resolve_max_features(self.max_features, p)
        rng = np.random.default_rng(self.seed)
        self.trees_, self.samples_ = [], []
        for _ in range(self.n_estimators):
            idx = bootstrap_indices(n, rng) if self.bootstrap else np.arange(n)
            tree = RandomizedTree(self.task, k, self.max_depth, self.min_samples_leaf, rng)
            tree.fit(X[idx], y[idx], n_classes=len(self.classes_) if self.task == "classification" else None)
            self.trees_.append(tree)
            self.samples_.append(idx)
        self.n_features_in_ = p
        return self

    def tree_predictions(self, X) -> np.ndarray:
        """Stacked per-tree outputs: (B, n, K) probabilities or (B, n) values."""
        return np.array([t.predict_value(X) for t in self.trees_])

    def predict_proba(self, X) -> np.ndarray:
        return self.tree_predictions(X).mean(axis=0)

    def predict(self, X) -> np.ndarray:
        out = self.tree_predictions(X).mean(axis=0)
        return self.classes_[out.argmax(axis=1)] if self.task == "classification" else out

    def staged_predict(self, X):
        """Forest prediction using the first 1, 2, ..., B trees."""
        running = None
        for b, t in enumerate(self.trees_, start=1):
            v = t.predict_value(X)
            running = v if running is None else running + v
            avg = running / b
            yield self.classes_[avg.argmax(axis=1)] if self.task == "classification" else avg

    def oob_prediction(self, X) -> np.ndarray:
        """For every training row, the average over the trees that did not see it."""
        return oob_average(self.tree_predictions(X), self.samples_, len(X))

    def oob_score(self, X) -> float:
        """OOB accuracy (classification) or OOB R^2 (regression); rows that are
        in-bag for every tree are skipped."""
        pred = self.oob_prediction(X)
        ok = ~np.isnan(pred.reshape(len(X), -1)).any(axis=1)
        if self.task == "classification":
            return float(np.mean(pred[ok].argmax(axis=1) == self.y_[ok]))
        resid = self.y_[ok] - pred[ok]
        return float(1 - resid @ resid / np.sum((self.y_[ok] - self.y_[ok].mean()) ** 2))

    def feature_importances(self) -> np.ndarray:
        """Mean decrease in impurity: each tree's MDI normalized to sum 1, then averaged."""
        per_tree = []
        for t in self.trees_:
            d = t.impurity_decreases()
            per_tree.append(d / d.sum() if d.sum() > 0 else d)
        return np.mean(per_tree, axis=0)


def oob_average(tree_outputs: np.ndarray, samples: list[np.ndarray], n: int) -> np.ndarray:
    """Average tree_outputs[b, i] over the trees b whose bootstrap sample does not
    contain row i. Rows that are in-bag for every tree get NaN."""
    tree_outputs = np.asarray(tree_outputs, dtype=float)
    total = np.zeros(tree_outputs.shape[1:])
    count = np.zeros(n)
    for out, idx in zip(tree_outputs, samples):
        oob = np.ones(n, dtype=bool)
        oob[idx] = False
        total[oob] += out[oob]
        count[oob] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        shape = (n,) + (1,) * (total.ndim - 1)
        return np.where(count.reshape(shape) > 0, total / count.reshape(shape), np.nan)


# ---- why averaging helps --------------------------------------------------

def averaged_variance(sigma2: float, rho: float, B: int) -> float:
    """Variance of the mean of B variables, each with variance sigma2 and
    pairwise correlation rho: rho*sigma2 + (1 - rho)*sigma2/B."""
    return rho * sigma2 + (1.0 - rho) * sigma2 / B


def error_decomposition(tree_errors: np.ndarray) -> dict[str, float]:
    """Exact decomposition of the ensemble's mean squared error.

    tree_errors[b, i] = prediction of tree b at point i minus the target.
    With m_bc = mean_i(e_b,i * e_c,i):
      tree_mse = average of m_bb, rho = (average of m_bc, b != c) / tree_mse,
      ensemble_mse = mean_i(mean_b e_b,i)^2 = tree_mse * (rho + (1 - rho) / B).
    """
    E = np.asarray(tree_errors, dtype=float)
    B, n = E.shape
    M = E @ E.T / n
    tree_mse = float(np.trace(M) / B)
    off = (M.sum() - np.trace(M)) / (B * (B - 1))
    rho = float(off / tree_mse)
    ens = float(np.mean(E.mean(axis=0) ** 2))
    return {"tree_mse": tree_mse, "rho": rho, "ensemble_mse": ens, "B": B}
