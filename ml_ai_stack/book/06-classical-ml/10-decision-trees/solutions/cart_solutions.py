"""Reference solutions for the chapter 6.10 exercises.

Exercise 1 (by hand). The split "pages <= 5.5" on the shop data sends visitors
with pages 1..5 left: C, A, F, H, I = (2 no, 3 yes), and pages 6..10 right:
J, D, B, E, G = (4 no, 1 yes).
  Gini left  = 1 - (0.4^2 + 0.6^2) = 0.48;  Gini right = 1 - (0.8^2 + 0.2^2) = 0.32
  weighted Gini = 0.5 * 0.48 + 0.5 * 0.32 = 0.40, decrease 0.48 - 0.40 = 0.08
  entropy left = H(0.4) = 0.971 bits, right = H(0.2) = 0.722 bits,
  weighted 0.846, information gain 0.971 - 0.846 = 0.125 bits.
For two classes with p = P(class 1): Gini = 1 - p^2 - (1-p)^2 = 2p(1-p), largest
(0.5) at p = 0.5; misclassification error = min(p, 1-p).

Exercise 2 (monotone invariance). A split "x_j <= t" only uses the order of the
values of x_j. A strictly increasing function f keeps that order, so every
partition reachable on x_j is reachable on f(x_j), with the same impurity, and
the greedy search makes the same choices. Thresholds change (they become
midpoints of f-values), but the training partition and the predictions do not.

Exercise 4 (XOR). The splits x1 <= 0.5 and x2 <= 0.5 leave each child with
half of each class, so their Gini decrease is exactly 0, even though together
they classify perfectly. Greedy CART therefore prefers some other root split
that shaves off a few points by chance (a tiny positive decrease), and a
depth-2 greedy tree is poor (about 61% training accuracy here). The perfect
depth-2 tree exists (xor_hand_tree_predict) but greedy search cannot see it,
because it judges each split only by its own decrease. A rule "split only if
the decrease is at least epsilon" would stop at the root altogether. Growing a
large tree (it does reach 100%, with more leaves) and pruning afterwards is the
safer strategy.
"""
from __future__ import annotations

import heapq

import numpy as np

from cart_scratch import CRITERIA, DecisionTreeScratch, Node, best_split, entropy, gini


def pages_split_impurities() -> dict[str, float]:
    """Exercise 1: impurities of the split pages <= 5.5 on the shop data."""
    pages = np.array([3, 8, 2, 7, 9, 4, 10, 5, 1, 6], dtype=float)
    bought = np.array([0, 0, 0, 0, 1, 1, 0, 1, 1, 0])
    left, right = bought[pages <= 5.5], bought[pages > 5.5]
    cl, cr, c = (np.bincount(v, minlength=2) for v in (left, right, bought))
    wl, wr = len(left) / len(bought), len(right) / len(bought)
    return {
        "gini_left": float(gini(cl)), "gini_right": float(gini(cr)),
        "weighted_gini": float(wl * gini(cl) + wr * gini(cr)),
        "info_gain_bits": float(entropy(c) - wl * entropy(cl) - wr * entropy(cr)),
    }


def same_tree_after_monotone_transform(X: np.ndarray, y: np.ndarray, max_depth: int = 4) -> bool:
    """Exercise 2: fit on X and on log(1 + X - min(X)); compare training predictions
    and the sequence of split features."""
    X = np.asarray(X, dtype=float)
    Xt = np.log1p(X - X.min(axis=0))
    a = DecisionTreeScratch(max_depth=max_depth).fit(X, y)
    b = DecisionTreeScratch(max_depth=max_depth).fit(Xt, y)
    same_pred = np.array_equal(a.predict(X), b.predict(Xt))
    same_feats = [n.feature for n in a.nodes()] == [n.feature for n in b.nodes()]
    return bool(same_pred and same_feats)


def information_gain(labels: np.ndarray, go_left: np.ndarray) -> float:
    """Exercise 3: entropy(parent) minus weighted entropy of the children, in bits."""
    labels = np.asarray(labels)
    go_left = np.asarray(go_left, dtype=bool)
    k = labels.max() + 1
    n = len(labels)
    parent = entropy(np.bincount(labels, minlength=k))
    left = entropy(np.bincount(labels[go_left], minlength=k))
    right = entropy(np.bincount(labels[~go_left], minlength=k))
    return float(parent - go_left.sum() / n * left - (~go_left).sum() / n * right)


def xor_data(n_per_corner: int = 25, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 4: points in the four corners of the unit square, label = XOR of
    (x1 > 0.5) and (x2 > 0.5), placed so every axis split is perfectly balanced."""
    rng = np.random.default_rng(seed)
    corners = [(0.25, 0.25, 0), (0.75, 0.75, 0), (0.25, 0.75, 1), (0.75, 0.25, 1)]
    X, y = [], []
    for cx, cy, label in corners:
        X.append(np.column_stack([cx + rng.uniform(-0.2, 0.2, n_per_corner),
                                  cy + rng.uniform(-0.2, 0.2, n_per_corner)]))
        y += [label] * n_per_corner
    return np.vstack(X), np.array(y)


def xor_root_gini_decreases(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exercise 4: Gini decrease of the split x_j <= 0.5 for each feature j."""
    root = gini(np.bincount(y, minlength=2))
    out = []
    for j in range(X.shape[1]):
        left = X[:, j] <= 0.5
        w = left.mean()
        out.append(root - w * gini(np.bincount(y[left], minlength=2))
                   - (1 - w) * gini(np.bincount(y[~left], minlength=2)))
    return np.array(out)


def xor_hand_tree_predict(X: np.ndarray) -> np.ndarray:
    """Exercise 4: the depth-2 tree "x1 <= 0.5, then x2 <= 0.5" that greedy search misses."""
    X = np.asarray(X, dtype=float)
    return ((X[:, 0] > 0.5) != (X[:, 1] > 0.5)).astype(int)


def grow_best_first(X: np.ndarray, y: np.ndarray, max_leaf_nodes: int,
                    criterion: str = "gini") -> DecisionTreeScratch:
    """Exercise 5: grow a classification tree best-first.

    Keep a frontier of leaves; always split the leaf whose best split has the
    largest weighted impurity decrease (n_t / N) * (I(t) - weighted child
    impurity), until the tree has max_leaf_nodes leaves or no leaf can be split.
    """
    X = np.asarray(X, dtype=float)
    tree = DecisionTreeScratch(criterion=criterion)
    tree.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
    tree.n_classes_ = len(tree.classes_)
    tree.n_features_in_ = X.shape[1]
    N = len(yi)
    imp = CRITERIA[criterion]

    def make(idx: np.ndarray) -> Node:
        counts = np.bincount(yi[idx], minlength=tree.n_classes_).astype(float)
        return Node(counts / counts.sum(), len(idx), float(imp(counts)))

    frontier, tie = [], 0

    def push(node: Node, idx: np.ndarray) -> None:
        nonlocal tie
        if node.impurity <= 1e-12 or len(idx) < 2:
            return
        split = best_split(X[idx], yi[idx], criterion, tree.n_classes_)
        if split is None:
            return
        gain = len(idx) / N * (node.impurity - split[2])
        heapq.heappush(frontier, (-gain, tie, node, idx, split))
        tie += 1

    tree.root_ = make(np.arange(N))
    push(tree.root_, np.arange(N))
    leaves = 1
    while frontier and leaves < max_leaf_nodes:
        _, _, node, idx, (f, thr, _) = heapq.heappop(frontier)
        node.feature, node.threshold = f, thr
        li, ri = idx[X[idx, f] <= thr], idx[X[idx, f] > thr]
        node.left, node.right = make(li), make(ri)
        leaves += 1
        push(node.left, li)
        push(node.right, ri)
    return tree
