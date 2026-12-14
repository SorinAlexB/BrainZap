"""Generalized additive models from scratch (chapter 6.22, Part B).

    g(E[y]) = b0 + f_1(x_1) + ... + f_p(x_p)

Each f_j is a P-spline: a cubic B-spline basis with a second-order difference penalty on its coefficients
(Eilers and Marx 1996). Fitted two ways: backfitting, and one penalized least-squares problem over the
stacked bases. The logistic version uses penalized iteratively reweighted least squares.
"""
from __future__ import annotations

import numpy as np

from spline_basis import bspline_basis, bspline_knot_vector


class PSplineTerm:
    """One smooth term: cubic B-spline basis on equally spaced knots over the training range."""

    def __init__(self, n_basis: int = 10, degree: int = 3):
        self.n_basis, self.degree = n_basis, degree

    def fit(self, x) -> "PSplineTerm":
        x = np.asarray(x, float)
        self.lo, self.hi = float(x.min()), float(x.max())
        n_int = self.n_basis - self.degree - 1
        interior = np.linspace(self.lo, self.hi, n_int + 2)[1:-1]
        self.t_ = bspline_knot_vector(self.lo, self.hi, interior, self.degree)
        B = bspline_basis(x, self.t_, self.degree)
        self.col_means_ = B.mean(axis=0)          # centring makes each f_j average to zero on the data
        D = np.diff(np.eye(self.n_basis), n=2, axis=0)
        # the tiny ridge removes the exact null direction left by centring (the coefficients' constant shift)
        self.penalty_ = D.T @ D + 1e-8 * np.eye(self.n_basis)
        return self

    def basis(self, x) -> np.ndarray:
        """Centred basis; values outside the training range are clipped to its ends."""
        return bspline_basis(x, self.t_, self.degree) - self.col_means_


def _design(terms: list[PSplineTerm], X: np.ndarray) -> tuple[np.ndarray, list[slice]]:
    blocks = [t.basis(X[:, j]) for j, t in enumerate(terms)]
    slices, start = [], 1
    for b in blocks:
        slices.append(slice(start, start + b.shape[1]))
        start += b.shape[1]
    return np.column_stack([np.ones(len(X))] + blocks), slices


def _penalty(terms, lam, p_total):
    P = np.zeros((p_total, p_total))
    start = 1
    for t, l in zip(terms, np.broadcast_to(lam, len(terms))):
        k = t.n_basis
        P[start:start + k, start:start + k] = l * t.penalty_
        start += k
    return P


class GAM:
    """Additive model fitted as one penalized problem.

    family 'gaussian' solves (D'D + P) beta = D'y. family 'binomial' repeats that with working weights
    and response (penalized IRLS).
    """

    def __init__(self, n_basis: int = 10, lam: float | list[float] = 1.0, family: str = "gaussian",
                 max_iter: int = 50, tol: float = 1e-8):
        self.n_basis, self.lam, self.family, self.max_iter, self.tol = n_basis, lam, family, max_iter, tol

    def fit(self, X, y) -> "GAM":
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.terms_ = [PSplineTerm(self.n_basis).fit(X[:, j]) for j in range(X.shape[1])]
        D, self.slices_ = _design(self.terms_, X)
        P = _penalty(self.terms_, self.lam, D.shape[1])
        if self.family == "gaussian":
            A = D.T @ D + P
            self.coef_ = np.linalg.solve(A, D.T @ y)
            self.hat_trace_ = float(np.trace(np.linalg.solve(A, D.T @ D)))
        else:
            beta = np.zeros(D.shape[1])
            beta[0] = np.log(y.mean() / (1 - y.mean()))
            for _ in range(self.max_iter):
                eta = D @ beta
                p = 1 / (1 + np.exp(-eta))
                w = np.clip(p * (1 - p), 1e-10, None)
                z = eta + (y - p) / w
                A = D.T @ (D * w[:, None]) + P
                new = np.linalg.solve(A, D.T @ (w * z))
                done = np.max(np.abs(new - beta)) < self.tol
                beta = new
                if done:
                    break
            self.coef_ = beta
            self.hat_trace_ = float(np.trace(np.linalg.solve(A, D.T @ (D * w[:, None]))))
        self.n_ = len(y)
        self.train_ = (D, y)
        return self

    def linear_predictor(self, X) -> np.ndarray:
        D, _ = _design(self.terms_, np.asarray(X, float))
        return D @ self.coef_

    def predict(self, X) -> np.ndarray:
        eta = self.linear_predictor(X)
        return eta if self.family == "gaussian" else 1 / (1 + np.exp(-eta))

    def component(self, j: int, x) -> np.ndarray:
        """The centred smooth f_j evaluated at x."""
        return self.terms_[j].basis(np.asarray(x, float)) @ self.coef_[self.slices_[j]]

    def gcv(self) -> float:
        """Generalized cross-validation score n RSS / (n - tr(S))^2 (gaussian family)."""
        D, y = self.train_
        rss = float(np.sum((y - D @ self.coef_) ** 2))
        return self.n_ * rss / (self.n_ - self.hat_trace_) ** 2


def choose_lambda_gcv(X, y, lams, n_basis: int = 10) -> tuple[float, list[float]]:
    scores = [GAM(n_basis, lam).fit(X, y).gcv() for lam in lams]
    return float(lams[int(np.argmin(scores))]), scores


def backfit(X, y, n_basis: int = 10, lam: float = 1.0, max_iter: int = 200, tol: float = 1e-10):
    """Backfitting for a gaussian additive model.

    Repeat: for each j, smooth the partial residual y - b0 - sum_{k != j} f_k on x_j with a penalized
    B-spline smoother, then centre it. Returns (b0, list of fitted component vectors on the data, iterations).
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    terms = [PSplineTerm(n_basis).fit(X[:, j]) for j in range(X.shape[1])]
    Bs = [t.basis(X[:, j]) for j, t in enumerate(terms)]
    smoothers = [B @ np.linalg.solve(B.T @ B + lam * t.penalty_, B.T) for B, t in zip(Bs, terms)]
    b0 = y.mean()
    f = [np.zeros(len(y)) for _ in terms]
    for it in range(1, max_iter + 1):
        change = 0.0
        for j in range(len(terms)):
            partial = y - b0 - sum(f[k] for k in range(len(terms)) if k != j)
            new = smoothers[j] @ partial
            new = new - new.mean()
            change = max(change, float(np.max(np.abs(new - f[j]))))
            f[j] = new
        if change < tol:
            break
    return b0, f, it
