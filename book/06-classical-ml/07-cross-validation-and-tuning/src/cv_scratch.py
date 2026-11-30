"""Cross-validation and hyperparameter search from scratch (chapter 6.7).

Folds are lists of (train_indices, test_indices) pairs of NumPy integer arrays,
the same shape scikit-learn's splitters yield. Models follow the scikit-learn
estimator interface (fit / predict / get_params), and every fit uses a fresh
`clone` so no state leaks from one fold to the next.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence

import numpy as np
from sklearn.base import clone

Folds = list[tuple[np.ndarray, np.ndarray]]


# ---------- splitting ----------

def fold_sizes(n: int, k: int) -> list[int]:
    """Sizes of k nearly equal folds of n items: the first n % k folds get one extra."""
    if not 2 <= k <= n:
        raise ValueError("need 2 <= k <= n")
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def kfold_indices(n: int, k: int, shuffle: bool = False, seed: int | None = None) -> Folds:
    """Split range(n) into k contiguous test folds (after an optional shuffle)."""
    order = np.arange(n)
    if shuffle:
        order = np.random.default_rng(seed).permutation(n)
    folds, start = [], 0
    for size in fold_sizes(n, k):
        test = order[start:start + size]
        train = np.concatenate([order[:start], order[start + size:]])
        folds.append((np.sort(train), np.sort(test)))
        start += size
    return folds


def stratified_kfold_indices(y, k: int, shuffle: bool = False, seed: int | None = None) -> Folds:
    """k folds whose class counts differ by at most one from fold to fold.

    Deal the sorted labels round-robin to the k folds to decide how many
    members of each class every fold receives; then hand each class's members
    (in index order, or shuffled) to the folds in that quantity. Without
    shuffling this reproduces scikit-learn's StratifiedKFold exactly.
    """
    y = np.asarray(y)
    # Encode classes in order of first appearance, as scikit-learn does.
    _, first, inverse = np.unique(y, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(first))
    codes = rank[inverse]
    n_classes = len(first)
    if np.bincount(codes).max() < k:
        raise ValueError("every class is smaller than k")
    ordered = np.sort(codes)
    allocation = np.array([np.bincount(ordered[i::k], minlength=n_classes) for i in range(k)])
    rng = np.random.default_rng(seed)
    test_fold = np.empty(len(y), dtype=int)
    for c in range(n_classes):
        fold_of_member = np.repeat(np.arange(k), allocation[:, c])
        if shuffle:
            rng.shuffle(fold_of_member)
        test_fold[codes == c] = fold_of_member
    idx = np.arange(len(y))
    return [(idx[test_fold != f], idx[test_fold == f]) for f in range(k)]


# ---------- scoring ----------

def cross_val_scores(model, X, y, folds: Folds, score: Callable) -> np.ndarray:
    """Fit a fresh copy of `model` on each training fold; score(y_true, y_pred) on its test fold."""
    X, y = np.asarray(X), np.asarray(y)
    out = []
    for train, test in folds:
        m = clone(model).fit(X[train], y[train])
        out.append(score(y[test], m.predict(X[test])))
    return np.array(out)


def summarize(scores) -> tuple[float, float]:
    """(mean, standard error) of k fold scores, treating them as independent (they are not quite)."""
    s = np.asarray(scores, float)
    return float(s.mean()), float(s.std(ddof=1) / math.sqrt(len(s)))


def loocv_mse_linear(X_raw, y) -> float:
    """Leave-one-out MSE of least squares with an intercept, from a single fit.

    CV(n) = mean(((y_i - yhat_i) / (1 - h_ii))^2), where h_ii are the diagonal
    entries of the hat matrix H = X (X^T X)^-1 X^T of the design matrix X = [1, X_raw].
    """
    X_raw, y = np.asarray(X_raw, float), np.asarray(y, float)
    X = np.column_stack([np.ones(len(X_raw)), X_raw])
    Q, _ = np.linalg.qr(X)                     # H = Q Q^T, so h_ii = squared row norms of Q
    h = np.sum(Q * Q, axis=1)
    resid = y - Q @ (Q.T @ y)
    return float(np.mean((resid / (1 - h)) ** 2))


# ---------- feature selection (for the leakage demo) ----------

def top_k_by_correlation(X, y, k: int) -> np.ndarray:
    """Indices of the k columns with the largest |Pearson correlation| with y."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    denom = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum())
    r = np.divide(Xc.T @ yc, denom, out=np.zeros(X.shape[1]), where=denom > 0)
    return np.sort(np.argsort(-np.abs(r), kind="stable")[:k])


def cv_with_selection(model, X, y, folds: Folds, k: int, score: Callable, inside: bool) -> np.ndarray:
    """Cross-validate 'select the top-k correlated columns, then fit'.

    inside=True repeats the selection on each training fold (honest).
    inside=False selects once on all rows before splitting (leaky).
    """
    X, y = np.asarray(X), np.asarray(y)
    cols_all = top_k_by_correlation(X, y, k)
    out = []
    for train, test in folds:
        cols = top_k_by_correlation(X[train], y[train], k) if inside else cols_all
        m = clone(model).fit(X[train][:, cols], y[train])
        out.append(score(y[test], m.predict(X[test][:, cols])))
    return np.array(out)


# ---------- hyperparameter search ----------

def param_grid(grid: dict[str, Sequence]) -> list[dict]:
    """Every combination of the listed values, keys in sorted order (as scikit-learn's ParameterGrid)."""
    keys = sorted(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def search(model, candidates: list[dict], X, y, folds: Folds, score: Callable) -> list[dict]:
    """Cross-validate every candidate setting; return one record per candidate, best (highest mean) first."""
    results = []
    for params in candidates:
        scores = cross_val_scores(clone(model).set_params(**params), X, y, folds, score)
        mean, se = summarize(scores)
        results.append({"params": params, "mean": mean, "se": se, "scores": scores})
    return sorted(results, key=lambda r: -r["mean"])  # stable: ties keep candidate order


def sample_params(space: dict[str, Callable[[np.random.Generator], object]], n: int, seed: int) -> list[dict]:
    """n random settings; each value of `space` draws one value from a generator."""
    rng = np.random.default_rng(seed)
    keys = sorted(space)
    return [{k: space[k](rng) for k in keys} for _ in range(n)]


def one_standard_error_choice(results: list[dict], simplicity: Callable[[dict], float]) -> dict:
    """The simplest candidate whose mean score is within one SE of the best.

    `simplicity(params)` is larger for simpler models (for example the ridge
    penalty alpha). Scores are 'higher is better'.
    """
    best = max(results, key=lambda r: r["mean"])
    ok = [r for r in results if r["mean"] >= best["mean"] - best["se"]]
    return max(ok, key=lambda r: simplicity(r["params"]))


def nested_cv(model, candidates: list[dict], X, y, outer: Folds, inner_k: int, score: Callable,
              seed: int = 0) -> tuple[np.ndarray, list[dict]]:
    """Outer folds estimate the error of the whole procedure 'tune on k inner folds, refit, predict'.

    Returns the outer-fold scores and the parameters chosen in each outer fold.
    """
    X, y = np.asarray(X), np.asarray(y)
    outer_scores, chosen = [], []
    for train, test in outer:
        inner = kfold_indices(len(train), inner_k, shuffle=True, seed=seed)
        best = search(model, candidates, X[train], y[train], inner, score)[0]["params"]
        m = clone(model).set_params(**best).fit(X[train], y[train])
        outer_scores.append(score(y[test], m.predict(X[test])))
        chosen.append(best)
    return np.array(outer_scores), chosen


def prob_random_search_hits(top_fraction: float, n_trials: int) -> float:
    """P(at least one of n independent random trials lands in the best `top_fraction` of the space)."""
    return 1 - (1 - top_fraction) ** n_trials


# ---------- a model whose hyperparameter is a feature subset ----------

class ColumnSubsetClassifier:
    """Logistic regression on a chosen subset of columns; the subset is a hyperparameter.

    Implements just enough of the scikit-learn estimator interface for
    `clone`, `set_params` and cross-validation.
    """

    def __init__(self, columns: tuple[int, ...] = (0,), C: float = 1.0):
        self.columns = columns
        self.C = C

    def get_params(self, deep: bool = True) -> dict:
        return {"columns": self.columns, "C": self.C}

    def set_params(self, **params) -> "ColumnSubsetClassifier":
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y) -> "ColumnSubsetClassifier":
        from sklearn.linear_model import LogisticRegression
        self.model_ = LogisticRegression(C=self.C).fit(np.asarray(X)[:, list(self.columns)], y)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model_.predict(np.asarray(X)[:, list(self.columns)])


# ---------- data mismatch: train / train-dev / dev ----------

def make_web_app(n_web: int = 4000, n_app: int = 600, shift: float = 2.5, flip: float = 0.05, seed: int = 0):
    """Plentiful 'web' rows and scarce 'app' rows with the same labelling rule but shifted inputs.

    Rule: y = [sin(3 x1) + 0.5 x2 > 0], with `flip` of the labels flipped at random. Web inputs have
    x1 ~ N(0, 1); app inputs have x1 ~ N(shift, 1), where web data is thin.
    """
    rng = np.random.default_rng(seed)

    def draw(n, mu):
        X = rng.normal(0, 1, (n, 2))
        X[:, 0] += mu
        y = (np.sin(3 * X[:, 0]) + 0.5 * X[:, 1] > 0).astype(int)
        return X, np.where(rng.random(n) < flip, 1 - y, y)

    return draw(n_web, 0.0), draw(n_app, shift)


def diagnose_errors(train_err: float, train_dev_err: float, dev_err: float, tol: float = 0.05,
                    floor: float = 0.0) -> list[str]:
    """Name the problems visible in three error rates.

    train_err: error on training rows. train_dev_err: error on held-out rows of the TRAINING distribution.
    dev_err: error on held-out rows of the TARGET distribution. floor: the lowest error you think is
    reachable (human or Bayes error). A gap bigger than tol is reported.
    """
    problems = []
    if train_err - floor > tol:
        problems.append("bias")
    if train_dev_err - train_err > tol:
        problems.append("variance")
    if dev_err - train_dev_err > tol:
        problems.append("data mismatch")
    return problems or ["none above tolerance"]


# ---------- successive halving ----------

def halving_schedule(n_configs: int, eta: int, min_budget: float) -> list[tuple[int, float]]:
    """(configurations alive, budget each) per round: n, n/eta, ... and b, b*eta, ... until one is left."""
    rounds, n, b = [], n_configs, min_budget
    while True:
        rounds.append((n, b))
        if n == 1:
            return rounds
        n, b = max(1, n // eta), b * eta


def successive_halving(evaluate: Callable[[dict, float], float], configs: list[dict], eta: int,
                       min_budget: float) -> dict:
    """Keep the best 1/eta of the configurations each round and give the survivors eta times more budget.

    evaluate(config, budget) returns a score (higher is better). Returns the best config, the
    per-round log and the total budget spent.
    """
    alive, budget, log, cost = list(configs), min_budget, [], 0.0
    while True:
        scores = [evaluate(c, budget) for c in alive]
        cost += budget * len(alive)
        order = np.argsort(scores)[::-1]
        log.append({"n": len(alive), "budget": budget, "best": float(scores[order[0]])})
        if len(alive) == 1:
            return {"best": alive[0], "log": log, "cost": cost}
        alive = [alive[i] for i in order[: max(1, len(alive) // eta)]]
        budget *= eta
