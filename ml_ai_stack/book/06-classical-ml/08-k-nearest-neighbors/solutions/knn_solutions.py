"""Reference solutions for the chapter 6.8 exercises.

Exercise 1 (by hand). Training points (label): A=(0,0) red, B=(1,3) red,
C=(3,1) blue, D=(4,4) blue, E=(2,2) blue. Query q=(1,1).
  Euclidean distances: A sqrt(2)=1.414, B 2, C 2, D sqrt(18)=4.243, E sqrt(2)=1.414.
  k=1: A and E tie at 1.414, so the answer depends on tie-breaking (A first by
  index gives red). k=3: A, E and one of B/C (tie at 2): red,blue + red -> red,
  or red,blue + blue -> blue; the tie decides again. k=5: 2 red, 3 blue -> blue.
  Manhattan distances: A 2, B 2, C 2, D 6, E 2. Four points tie at 2: with k=3
  the vote is entirely decided by tie-breaking. Lesson: small integer grids are
  full of ties; distance weights do not help when tied neighbours are equally
  far, an odd k does not help either.

Exercise 2 (why scale). For two independent draws a, b of a feature with
variance s_j^2, E[(a_j - b_j)^2] = 2 s_j^2. So the expected squared Euclidean
distance is 2 * sum_j s_j^2 and feature j contributes the share
s_j^2 / sum_i s_i^2. On wine, proline (std 314) contributes about 99.8%.
After standardizing, every feature contributes 1/13.

Exercise 4 (how much data). With n uniform points in [0,1]^d, a sub-cube of
edge e holds about n * e^d points. To have k of them inside, n >= k / e^d.
For k = 10, e = 0.1: d = 1 needs 100 points, d = 2 needs 1,000, d = 10 needs
10^11. Neighbourhoods that are both local and populated need data exponential
in d; that is the curse of dimensionality.

Exercise 5 (Cover and Hart). For two equally likely classes with
x | y=0 ~ N(-1, 1) and x | y=1 ~ N(+1, 1), eta(x) = P(y=1 | x) = sigmoid(2x),
the Bayes rule predicts 1 when x > 0 and errs with probability Phi(-1) = 0.1587.
The asymptotic 1-NN error is E[2 eta (1 - eta)] = 0.2248 (numerical integral),
inside the bounds [R*, 2R*(1-R*)] = [0.1587, 0.2670]. A simulation with
20,000 training points gives a 1-NN error close to 0.2248, and kNN with
k = 101 gets close to the Bayes error.
"""
from __future__ import annotations

import numpy as np
from scipy import integrate, special, stats

from knn_scratch import KNNClassifier, pairwise_distances


def toy_exercise_points():
    """The five training points and the query of exercise 1."""
    X = np.array([[0, 0], [1, 3], [3, 1], [4, 4], [2, 2]], dtype=float)
    y = np.array(["red", "red", "blue", "blue", "blue"])
    return X, y, np.array([[1.0, 1.0]])


def distance_share(X: np.ndarray) -> np.ndarray:
    """Share of the expected squared Euclidean distance between two random rows
    that each feature contributes: var_j / sum of variances."""
    v = np.asarray(X, dtype=float).var(axis=0)
    return v / v.sum()


def loo_knn_accuracy(X: np.ndarray, y: np.ndarray, k: int) -> float:
    """Leave-one-out accuracy of a uniform-vote kNN classifier from one distance matrix:
    each point is classified by its k nearest *other* points."""
    X = np.asarray(X, dtype=float)
    classes, yi = np.unique(np.asarray(y), return_inverse=True)
    D = pairwise_distances(X, X)
    np.fill_diagonal(D, np.inf)            # a point may not vote for itself
    idx = np.argsort(D, axis=1, kind="stable")[:, :k]
    votes = np.stack([(yi[idx] == c).sum(axis=1) for c in range(len(classes))], axis=1)
    return float(np.mean(votes.argmax(axis=1) == yi))


def points_needed(edge: float, k: int, d: int) -> float:
    """Uniform points in [0,1]^d needed so that, on average, k of them fall in a sub-cube of this edge."""
    return k / edge ** d


def bayes_error_two_gaussians() -> float:
    """Bayes error for equal priors and N(-1,1) vs N(1,1): Phi(-1)."""
    return float(stats.norm.cdf(-1.0))


def asymptotic_1nn_error_two_gaussians() -> float:
    """E[2 eta(x)(1 - eta(x))] under the mixture density, with eta(x) = sigmoid(2x)."""
    def integrand(x: float) -> float:
        eta = special.expit(2.0 * x)
        density = 0.5 * stats.norm.pdf(x, -1) + 0.5 * stats.norm.pdf(x, 1)
        return 2 * eta * (1 - eta) * density
    return float(integrate.quad(integrand, -np.inf, np.inf)[0])


def cover_hart_bounds(bayes: float, n_classes: int = 2) -> tuple[float, float]:
    """(lower, upper) asymptotic bounds on the 1-NN error: R* and R*(2 - K R*/(K-1))."""
    return bayes, bayes * (2 - n_classes * bayes / (n_classes - 1))


def simulate_knn_error(n_train: int, k: int, n_test: int = 4000, seed: int = 0) -> float:
    """Test error of uniform kNN on the two-Gaussian problem (1-D)."""
    rng = np.random.default_rng(seed)

    def draw(n: int):
        y = rng.integers(0, 2, n)
        return (rng.normal(size=n) + 2 * y - 1)[:, None], y

    X_tr, y_tr = draw(n_train)
    X_te, y_te = draw(n_test)
    clf = KNNClassifier(k=k).fit(X_tr, y_tr)
    pred = np.empty(n_test, dtype=int)
    for s in range(0, n_test, 500):            # in chunks to keep the distance matrix small
        pred[s:s + 500] = clf.predict(X_te[s:s + 500])
    return float(np.mean(pred != y_te))
