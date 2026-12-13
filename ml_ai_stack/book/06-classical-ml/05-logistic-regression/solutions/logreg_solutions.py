"""Reference solutions for the chapter 6.5 exercises.

Exercise 1 (derivation). With an intercept and no penalty, the optimality
condition for b is dNLL/db = sum_i (p_i - y_i) = 0, so the average predicted
probability on the training set equals the fraction of positives. With an L2
penalty this still holds, because b is not penalized.

Exercise 2 (answer). Least squares on 0/1 labels predicts values below 0 and
above 1 for points far from the boundary, so its outputs are not probabilities,
and those far points pull the fitted line toward them even when they are
already classified correctly.

Exercise 4 (answer). J / (C n) is J times a positive constant, which changes
its value but not where its minimum is.

Exercise 5 (answer). Adding the same constant to every intercept b_k adds it
to every class score, which cancels in the softmax, so the intercepts are only
determined up to a common shift (W is pinned down by the penalty). The
gradient with respect to b, C * sum_i (P_i - Y_i), sums to zero over the
classes, so a gradient-based solver started at b = 0 keeps sum_k b_k = 0.
scikit-learn's solver also starts from zero, which is why the intercepts
happen to agree too.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from logreg_scratch import fit_newton, sigmoid


def base_rate_check(X: np.ndarray, y: np.ndarray, C: float = 1.0) -> tuple[float, float]:
    """Exercise 1: (mean predicted probability, mean label) on the training set."""
    theta, _ = fit_newton(X, y, C)
    p = sigmoid(theta[0] + X @ theta[1:])
    return float(p.mean()), float(np.mean(y))


def linear_probability_range(X_raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Exercise 2: min and max of least-squares predictions on 0/1 labels."""
    X = np.column_stack([np.ones(len(X_raw)), X_raw])
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ w
    return float(pred.min()), float(pred.max())


def irls(X_raw: np.ndarray, y: np.ndarray, n_iter: int = 25) -> np.ndarray:
    """Exercise 3: unpenalized logistic regression by iteratively reweighted least squares.

    Each step solves the weighted least-squares problem
    (X^T S X) theta = X^T S z with S = diag(p(1-p)) and z = X theta + (y - p) / (p(1-p)).
    """
    X = np.column_stack([np.ones(len(X_raw)), X_raw])
    theta = np.zeros(X.shape[1])
    for _ in range(n_iter):
        p = sigmoid(X @ theta)
        s = p * (1 - p)
        z = X @ theta + (y - p) / s
        theta = np.linalg.solve(X.T @ (X * s[:, None]), X.T @ (s * z))
    return theta


def fit_sgd_logistic(X: np.ndarray, y: np.ndarray, C: float = 1.0, epochs: int = 300,
                     batch_size: int = 32, lr: float = 2.0, seed: int = 0) -> np.ndarray:
    """Exercise 4: mini-batch SGD on J / (C n), i.e. mean log-loss + ||w||^2 / (2 C n).

    Dividing J by the constant C*n does not move the minimum but makes a single
    learning rate work for any data size. The step decays as lr / sqrt(1 + epoch).
    """
    rng = np.random.default_rng(seed)
    n, p = X.shape
    theta = np.zeros(p + 1)
    for epoch in range(epochs):
        step = lr / np.sqrt(1 + epoch)
        for batch in np.array_split(rng.permutation(n), max(1, n // batch_size)):
            Xb, yb = X[batch], y[batch]
            err = sigmoid(theta[0] + Xb @ theta[1:]) - yb
            g = np.concatenate([[err.mean()], Xb.T @ err / len(batch) + theta[1:] / (C * n)])
            theta -= step * g
    return theta


def softmax(Z: np.ndarray) -> np.ndarray:
    """Row-wise softmax, shifted by the row maximum for stability."""
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def softmax_objective_and_grad(params: np.ndarray, X: np.ndarray, y: np.ndarray, C: float,
                               n_classes: int) -> tuple[float, np.ndarray]:
    """Exercise 5: J = 0.5 * sum_k ||w_k||^2 + C * sum_i -log p_{i, y_i} and its gradient.

    params packs W (p x K) followed by the K intercepts. The gradient of the
    data term with respect to W is X^T (P - Y), with Y the one-hot labels.
    """
    n, p = X.shape
    W = params[: p * n_classes].reshape(p, n_classes)
    b = params[p * n_classes:]
    P = softmax(X @ W + b)
    Y = np.eye(n_classes)[y]
    Z = X @ W + b
    logZ = Z.max(axis=1) + np.log(np.exp(Z - Z.max(axis=1, keepdims=True)).sum(axis=1))
    nll = float(np.sum(logZ - Z[np.arange(n), y]))
    J = 0.5 * float(np.sum(W ** 2)) + C * nll
    gW = C * X.T @ (P - Y) + W
    gb = C * (P - Y).sum(axis=0)
    return J, np.concatenate([gW.ravel(), gb])


class SoftmaxRegressionScratch:
    """Exercise 5: multinomial logistic regression with scikit-learn's L2 objective.

    Our own objective and gradient, minimized with SciPy's L-BFGS.
    """

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SoftmaxRegressionScratch":
        self.classes_, yi = np.unique(y, return_inverse=True)
        K, p = len(self.classes_), X.shape[1]
        res = minimize(softmax_objective_and_grad, np.zeros(p * K + K), jac=True,
                       args=(X, yi, self.C, K), method="L-BFGS-B",
                       options={"maxiter": 10_000, "gtol": 1e-10, "ftol": 1e-15})
        self.coef_ = res.x[: p * K].reshape(p, K).T
        self.intercept_ = res.x[p * K:]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(X @ self.coef_.T + self.intercept_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


