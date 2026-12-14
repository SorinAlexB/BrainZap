"""CART decision trees from scratch (Breiman et al. 1984): classification with
Gini or entropy, regression with squared error, impurity-based feature
importances, and minimal cost-complexity (weakest-link) pruning.

The conventions follow scikit-learn's DecisionTreeClassifier/Regressor so the
two can be compared: thresholds are midpoints between consecutive distinct
values, a sample goes left when x[feature] <= threshold, entropy is in bits,
and pruning uses R(t) = (n_t / n) * impurity(t).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def gini(counts: np.ndarray) -> np.ndarray:
    """Gini impurity 1 - sum_k p_k^2 of class counts (last axis = classes)."""
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, n, out=np.zeros_like(counts), where=n > 0)
    return 1.0 - (p ** 2).sum(axis=-1)


def entropy(counts: np.ndarray) -> np.ndarray:
    """Entropy -sum_k p_k log2 p_k of class counts (last axis = classes), in bits."""
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, n, out=np.zeros_like(counts), where=n > 0)
    logp = np.log2(p, out=np.zeros_like(p), where=p > 0)
    return -(p * logp).sum(axis=-1)


CRITERIA = {"gini": gini, "entropy": entropy}


@dataclass
class Node:
    """One node of a binary tree. Leaves have feature == -1."""
    value: np.ndarray            # class proportions (classification) or [mean] (regression)
    n_samples: int
    impurity: float
    feature: int = -1
    threshold: float = np.nan
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def best_split(X: np.ndarray, y: np.ndarray, criterion: str, n_classes: int,
               min_samples_leaf: int = 1, features=None):
    """Exhaustive CART split search at one node.

    Returns (feature, threshold, weighted child impurity) of the split that
    minimizes (n_L * imp_L + n_R * imp_R) / n, or None if no valid split.
    Ties keep the first feature (in the order given) and the lowest threshold.
    y holds class indices 0..n_classes-1, or real targets if criterion == "squared_error".
    """
    n, p = X.shape
    best = None
    for f in (range(p) if features is None else features):
        order = np.argsort(X[:, f], kind="stable")
        xs = X[order, f]
        n_left = np.arange(1, n)                          # sizes of the left child
        n_right = n - n_left
        if criterion == "squared_error":
            ys = y[order]
            s, s2 = np.cumsum(ys), np.cumsum(ys ** 2)
            sl, s2l = s[:-1], s2[:-1]
            sr, s2r = s[-1] - sl, s2[-1] - s2l
            # n * variance = sum(y^2) - (sum y)^2 / n, for each side
            child = (s2l - sl ** 2 / n_left) + (s2r - sr ** 2 / n_right)
            child = child / n
        else:
            onehot = np.eye(n_classes)[y[order]]
            left = np.cumsum(onehot, axis=0)[:-1]
            right = left[-1] + onehot[-1] - left
            imp = CRITERIA[criterion]
            child = (n_left * imp(left) + n_right * imp(right)) / n
        valid = (xs[1:] > xs[:-1] + 1e-7) & (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
        if not valid.any():
            continue
        cand = np.where(valid, child, np.inf)
        i = int(np.argmin(cand))
        if best is None or cand[i] < best[2] - 1e-12:
            threshold = xs[i] / 2.0 + xs[i + 1] / 2.0
            if threshold == xs[i + 1]:                    # rounding pushed it onto the right value
                threshold = xs[i]
            best = (f, float(threshold), float(cand[i]))
    return best


class DecisionTreeScratch:
    """Greedy CART tree. criterion: "gini", "entropy" (classification) or
    "squared_error" (regression)."""

    def __init__(self, criterion: str = "gini", max_depth: int | None = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    @property
    def is_classifier(self) -> bool:
        return self.criterion != "squared_error"

    def _make_leaf(self, y: np.ndarray) -> Node:
        if self.is_classifier:
            counts = np.bincount(y, minlength=self.n_classes_).astype(float)
            return Node(counts / counts.sum(), len(y), float(CRITERIA[self.criterion](counts)))
        return Node(np.array([y.mean()]), len(y), float(y.var()))

    def _grow(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        node = self._make_leaf(y)
        if (node.impurity <= 1e-12 or len(y) < self.min_samples_split
                or len(y) < 2 * self.min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node
        split = best_split(X, y, self.criterion, getattr(self, "n_classes_", 0), self.min_samples_leaf)
        if split is None:
            return node
        node.feature, node.threshold, _ = split
        go_left = X[:, node.feature] <= node.threshold
        node.left = self._grow(X[go_left], y[go_left], depth + 1)
        node.right = self._grow(X[~go_left], y[~go_left], depth + 1)
        return node

    def fit(self, X, y) -> "DecisionTreeScratch":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if self.is_classifier:
            self.classes_, y = np.unique(y, return_inverse=True)
            self.n_classes_ = len(self.classes_)
        else:
            y = y.astype(float)
        self.n_features_in_ = X.shape[1]
        self.root_ = self._grow(X, y, depth=0)
        return self

    def _leaf_values(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        width = self.n_classes_ if self.is_classifier else 1
        out = np.empty((len(X), width))

        def route(node: Node, idx: np.ndarray) -> None:
            if node.is_leaf:
                out[idx] = node.value
                return
            go_left = X[idx, node.feature] <= node.threshold
            route(node.left, idx[go_left])
            route(node.right, idx[~go_left])

        route(self.root_, np.arange(len(X)))
        return out

    def predict_proba(self, X) -> np.ndarray:
        """Class proportions of the leaf each row lands in."""
        return self._leaf_values(X)

    def predict(self, X) -> np.ndarray:
        values = self._leaf_values(X)
        if self.is_classifier:
            return self.classes_[np.argmax(values, axis=1)]
        return values[:, 0]

    # ---- inspection ---------------------------------------------------
    def nodes(self) -> list[Node]:
        """All nodes in depth-first (pre-order) order, root first."""
        out, stack = [], [self.root_]
        while stack:
            node = stack.pop()
            out.append(node)
            if not node.is_leaf:
                stack.extend([node.right, node.left])
        return out

    def n_leaves(self) -> int:
        return sum(node.is_leaf for node in self.nodes())

    def depth(self) -> int:
        def d(node: Node) -> int:
            return 0 if node.is_leaf else 1 + max(d(node.left), d(node.right))
        return d(self.root_)

    def feature_importances(self) -> np.ndarray:
        """Mean decrease in impurity: for each feature, the sum over its splits of
        (n_t * imp_t - n_L * imp_L - n_R * imp_R) / n, normalized to sum to 1."""
        imp = np.zeros(self.n_features_in_)
        for node in self.nodes():
            if not node.is_leaf:
                L, R = node.left, node.right
                imp[node.feature] += (node.n_samples * node.impurity - L.n_samples * L.impurity
                                      - R.n_samples * R.impurity)
        total = imp.sum()
        return imp / total if total > 0 else imp

    def export_text(self, feature_names=None, decimals: int = 2) -> str:
        """Indented text rendering of the tree, one line per node."""
        names = feature_names or [f"x{j}" for j in range(self.n_features_in_)]
        lines = []

        def show(node: Node, indent: str) -> None:
            if node.is_leaf:
                if self.is_classifier:
                    label = self.classes_[int(np.argmax(node.value))]
                    lines.append(f"{indent}predict {label}  (n={node.n_samples}, "
                                 f"proportions {np.round(node.value, decimals).tolist()})")
                else:
                    lines.append(f"{indent}predict {node.value[0]:.{decimals}f}  (n={node.n_samples})")
                return
            lines.append(f"{indent}if {names[node.feature]} <= {node.threshold:.{decimals}f}:")
            show(node.left, indent + "    ")
            lines.append(f"{indent}else:")
            show(node.right, indent + "    ")

        show(self.root_, "")
        return "\n".join(lines)


# ---- minimal cost-complexity pruning ------------------------------------

def _subtree_stats(node: Node, n_total: int) -> tuple[float, int]:
    """(R(T_t), number of leaves of T_t) with R(leaf) = n_leaf / n_total * impurity."""
    if node.is_leaf:
        return node.n_samples / n_total * node.impurity, 1
    rl, ll = _subtree_stats(node.left, n_total)
    rr, lr = _subtree_stats(node.right, n_total)
    return rl + rr, ll + lr


def _weakest_link(root: Node, n_total: int):
    """Internal node with the smallest g(t) = (R(t) - R(T_t)) / (|leaves(T_t)| - 1)."""
    best_node, best_g = None, np.inf
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_leaf:
            continue
        r_branch, leaves = _subtree_stats(node, n_total)
        g = (node.n_samples / n_total * node.impurity - r_branch) / (leaves - 1)
        if g < best_g:
            best_node, best_g = node, g
        stack.extend([node.right, node.left])
    return best_node, best_g


def _copy(node: Node) -> Node:
    new = Node(node.value, node.n_samples, node.impurity, node.feature, node.threshold)
    if not node.is_leaf:
        new.left, new.right = _copy(node.left), _copy(node.right)
    return new


def cost_complexity_path(tree: DecisionTreeScratch) -> tuple[np.ndarray, np.ndarray]:
    """Weakest-link pruning sequence. Returns (alphas, total leaf impurities):
    alphas[k] is the alpha at which the k-th pruning happens (alphas[0] = 0 for
    the full tree), impurities[k] is R(T) of the tree after it."""
    root = _copy(tree.root_)
    n = root.n_samples
    alphas, impurities = [0.0], [_subtree_stats(root, n)[0]]
    while not root.is_leaf:
        node, g = _weakest_link(root, n)
        node.left = node.right = None
        node.feature, node.threshold = -1, np.nan
        alphas.append(max(g, alphas[-1]))           # g can dip by rounding; the path is monotone
        impurities.append(_subtree_stats(root, n)[0])
    return np.array(alphas), np.array(impurities)


def prune(tree: DecisionTreeScratch, alpha: float) -> DecisionTreeScratch:
    """Return a copy of tree pruned at complexity parameter alpha: collapse the
    weakest link while its g(t) <= alpha. The result minimizes R(T) + alpha * |leaves(T)|."""
    pruned = DecisionTreeScratch(tree.criterion, tree.max_depth, tree.min_samples_split,
                                 tree.min_samples_leaf)
    pruned.__dict__.update({k: v for k, v in tree.__dict__.items() if k.endswith("_")})
    pruned.root_ = _copy(tree.root_)
    n = pruned.root_.n_samples
    while not pruned.root_.is_leaf:
        node, g = _weakest_link(pruned.root_, n)
        if g > alpha:
            break
        node.left = node.right = None
        node.feature, node.threshold = -1, np.nan
    return pruned
