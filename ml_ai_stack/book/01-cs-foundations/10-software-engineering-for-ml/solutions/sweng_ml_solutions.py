"""Reference solutions for the chapter 1.10 exercises.

Exercise 1 (written part). With desired = 0 and atol = 0 the rule becomes
|actual| <= rtol * 0 = 0, so only an exact 0 passes: any rounding error, such
as 1e-17, fails. Values that should be zero need an absolute tolerance.

Exercise 4 (the bug). For k = 0 the slice [-0:] is [0:], the whole list, so
top_k_buggy returns every index instead of none. Use [len - k:] instead, or
handle k = 0 separately.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from sweng_ml import shrink


# ---------------------------------------------------------------- exercise 1


def assert_close(actual, desired, rtol: float = 1e-7, atol: float = 0.0) -> None:
    """Raise AssertionError with a short report if actual and desired differ."""
    a = np.asarray(actual, dtype=float)
    d = np.asarray(desired, dtype=float)
    if a.shape != d.shape:
        raise AssertionError(f"shape mismatch: actual {a.shape} vs desired {d.shape}")
    diff = np.abs(a - d)
    bad = ~(diff <= atol + rtol * np.abs(d))       # NaN differences count as bad
    if bad.any():
        raise AssertionError(
            f"{int(bad.sum())} of {a.size} elements differ; "
            f"max abs difference {float(np.nanmax(np.where(bad, diff, 0))):.3g} "
            f"(rtol={rtol}, atol={atol})")


# ---------------------------------------------------------------- exercise 2


def standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (Z, mean, std) with zero-mean, unit-std columns; constant columns map to 0."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (rows x features), got shape {X.shape}")
    if X.shape[0] == 0:
        raise ValueError("X has no rows")
    mean = X.mean(axis=0)
    std = X.std(axis=0)                     # population std (ddof=0), like StandardScaler
    safe = np.where(std == 0, 1.0, std)     # constant column: (x - mean) is 0 anyway
    return (X - mean) / safe, mean, std


# ---------------------------------------------------------------- exercise 3


def split_indices(n: int, test_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random train/test split of 0..n-1 with round(n * test_frac) test indices."""
    if not 0 <= test_frac <= 1:
        raise ValueError("test_frac must be in [0, 1]")
    perm = np.random.default_rng(seed).permutation(n)
    n_test = round(n * test_frac)
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


def split_with_replacement(n: int, test_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A buggy split: draws test indices with replacement, so some repeat."""
    rng = np.random.default_rng(seed)
    test = rng.integers(0, n, size=round(n * test_frac))
    train = np.setdiff1d(np.arange(n), test)
    return train, test


def split_violations(split_fn: Callable, n: int, test_frac: float, seed: int) -> list[str]:
    """Names of the split properties that split_fn breaks for these arguments."""
    train, test = (np.asarray(a) for a in split_fn(n, test_frac, seed))
    out = []
    if np.intersect1d(train, test).size > 0:
        out.append("disjoint")
    together = np.concatenate([train, test])
    if together.size != n or not np.array_equal(np.sort(together), np.arange(n)):
        out.append("complete")
    if test.size != round(n * test_frac):
        out.append("size")
    train2, test2 = split_fn(n, test_frac, seed)
    if not (np.array_equal(train, train2) and np.array_equal(test, test2)):
        out.append("deterministic")
    return out


# ---------------------------------------------------------------- exercise 4


def top_k_buggy(scores, k):
    return sorted(range(len(scores)), key=lambda i: scores[i])[-k:]


def top_k(scores, k: int) -> list[int]:
    """Indices of the k largest scores, largest first."""
    if not 0 <= k <= len(scores):
        raise ValueError("k must be between 0 and len(scores)")
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return order[:k]


def _top_k_reference(scores, k):
    return set(np.argsort(scores)[::-1][:k].tolist())


def find_top_k_bug(seed: int, trials: int = 500) -> tuple[list[float], int] | None:
    """Random-test top_k_buggy; return a shrunk failing (scores, k), or None."""
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        n = int(rng.integers(1, 15))
        scores = rng.permutation(100)[:n].astype(float).tolist()   # distinct
        k = int(rng.integers(0, n + 1))

        def fails(s, k=k):
            return k <= len(s) and set(top_k_buggy(s, k)) != _top_k_reference(s, k)

        if fails(scores):
            return shrink(scores, fails), k
    return None


# ---------------------------------------------------------------- exercise 5


def sq_dist(a, b) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _vote(labels) -> int:
    values, counts = np.unique(labels, return_counts=True)
    return int(values[np.argmax(counts)])      # argmax takes the first: the smallest label


def knn_predict_loops(X_train, y_train, X_test, k: int) -> np.ndarray:
    """k-NN by brute force with Python loops; distance ties go to the smaller index."""
    X_train, X_test = np.asarray(X_train).tolist(), np.asarray(X_test).tolist()
    preds = []
    for q in X_test:
        d = [sq_dist(q, x) for x in X_train]
        nearest = sorted(range(len(d)), key=lambda i: (d[i], i))[:k]
        preds.append(_vote(np.asarray(y_train)[nearest]))
    return np.array(preds)


def knn_predict_fast(X_train, y_train, X_test, k: int) -> np.ndarray:
    """Same predictions as knn_predict_loops, with array operations only.

    Distances use exact differences (not the |a|^2 + |b|^2 - 2ab expansion)
    so that ties and near-ties come out as in the loop version. A stable
    argsort breaks distance ties by index.

    Why scikit-learn may disagree on a few points: when several training
    points are at exactly the same distance (iris has duplicate rows), which
    of them counts as one of the k nearest depends on the search algorithm,
    and KNeighborsClassifier does not promise the smaller-index rule.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)
    D = ((X_test[:, None, :] - X_train[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argsort(D, axis=1, kind="stable")[:, :k]
    labels = np.unique(y_train)
    neigh = y_train[nearest]                                   # (n_test, k)
    counts = (neigh[:, :, None] == labels[None, None, :]).sum(axis=1)
    return labels[np.argmax(counts, axis=1)]


# ---------------------------------------------------------------------------
# Exercise 6: unused local variables (flake8 F841)
# ---------------------------------------------------------------------------

import ast  # noqa: E402


def unused_variables(source: str) -> list[tuple[int, str, str]]:
    """Report (line, 'F841', message) for names a function assigns with `=` but never reads.

    Only plain assignments to a name count (not loop variables or tuple unpacking),
    names starting with an underscore are skipped, and a read anywhere inside the
    function, including nested functions, counts as a use.
    """
    findings = set()
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        assigned: dict[str, int] = {}
        loaded = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assigned.setdefault(target.id, target.lineno)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                loaded.add(node.id)
        for name, line in assigned.items():
            if name not in loaded and not name.startswith("_"):
                findings.add((line, "F841", f"local variable '{name}' assigned but never used"))
    return sorted(findings)
