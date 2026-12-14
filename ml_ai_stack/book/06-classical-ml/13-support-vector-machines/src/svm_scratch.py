"""Support vector machines from scratch.

- A linear soft-margin SVM trained by subgradient descent on the primal
  objective 0.5*||w||^2 + C * sum(max(0, 1 - y_i (w.x_i + b))).
- Kernel functions (linear, polynomial, RBF).
- A kernel SVM trained on the dual with SMO, using the maximal-violating-pair
  rule that LIBSVM (behind scikit-learn's SVC) also uses.

Labels are -1 and +1 throughout.
"""
from __future__ import annotations

import numpy as np


def hinge_loss(margins: np.ndarray) -> np.ndarray:
    """max(0, 1 - m) for functional margins m = y * f(x)."""
    return np.maximum(0.0, 1.0 - np.asarray(margins, dtype=float))


def primal_objective(w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray, C: float) -> float:
    """0.5*||w||^2 + C * sum of hinge losses (the soft-margin SVM objective)."""
    return float(0.5 * w @ w + C * hinge_loss(y * (X @ w + b)).sum())


def _check_labels(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if not np.all(np.isin(y, (-1.0, 1.0))):
        raise ValueError("labels must be -1 or +1")
    return y


class LinearSVMScratch:
    """Soft-margin linear SVM by full-batch subgradient descent.

    The objective is (lam/2)||w||^2 + (1/n) sum hinge, with lam = 1/(n*C); it is
    the usual C-form divided by n*C, so it has the same minimizer. The step size
    1/(lam*t) is the Pegasos schedule for a lam-strongly convex objective.
    We keep the iterate with the lowest objective seen.
    """

    def __init__(self, C: float = 1.0, n_iter: int = 2000):
        self.C = C
        self.n_iter = n_iter

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearSVMScratch":
        X = np.asarray(X, dtype=float)
        y = _check_labels(y)
        n, d = X.shape
        lam = 1.0 / (n * self.C)
        w, b = np.zeros(d), 0.0
        best = (np.inf, w.copy(), b)
        self.objective_: list[float] = []
        for t in range(1, self.n_iter + 1):
            margins = y * (X @ w + b)
            active = margins < 1                       # rows with nonzero hinge loss
            grad_w = lam * w - (y[active, None] * X[active]).sum(axis=0) / n
            grad_b = -y[active].sum() / n
            eta = 1.0 / (lam * t)
            w = w - eta * grad_w
            b = b - eta * grad_b
            obj = primal_objective(w, b, X, y, self.C)
            self.objective_.append(obj)
            if obj < best[0]:
                best = (obj, w.copy(), b)
        _, self.coef_, self.intercept_ = best
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0, 1, -1)


def linear_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.asarray(A, float) @ np.asarray(B, float).T


def polynomial_kernel(A: np.ndarray, B: np.ndarray, degree: int = 3, gamma: float = 1.0,
                      coef0: float = 1.0) -> np.ndarray:
    """(gamma * <a, b> + coef0) ** degree."""
    return (gamma * linear_kernel(A, B) + coef0) ** degree


def rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """exp(-gamma * ||a - b||^2)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(sq, 0.0))


class KernelSVMScratch:
    """Soft-margin kernel SVM solved in the dual with SMO.

    Dual: minimize 0.5 * a^T Q a - sum(a), Q_ij = y_i y_j K(x_i, x_j),
    subject to 0 <= a_i <= C and sum(a_i y_i) = 0.
    Each step picks the maximal violating pair (i, j), moves along the
    feasible direction that changes only a_i and a_j, and clips to the box.
    """

    def __init__(self, C: float = 1.0, kernel: str = "rbf", gamma: float = 1.0,
                 degree: int = 3, coef0: float = 1.0, tol: float = 1e-6, max_iter: int = 100_000):
        self.C, self.kernel, self.gamma = C, kernel, gamma
        self.degree, self.coef0, self.tol, self.max_iter = degree, coef0, tol, max_iter

    def _k(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.kernel == "linear":
            return linear_kernel(A, B)
        if self.kernel == "poly":
            return polynomial_kernel(A, B, self.degree, self.gamma, self.coef0)
        if self.kernel == "rbf":
            return rbf_kernel(A, B, self.gamma)
        raise ValueError(f"unknown kernel {self.kernel!r}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KernelSVMScratch":
        X = np.asarray(X, dtype=float)
        y = _check_labels(y)
        n, C = len(y), self.C
        K = self._k(X, X)
        alpha = np.zeros(n)
        G = -np.ones(n)                                # gradient of the dual objective, Q a - 1
        self.n_iter_ = 0
        for it in range(self.max_iter):
            minus_yG = -y * G
            up = ((y == 1) & (alpha < C)) | ((y == -1) & (alpha > 0))
            low = ((y == -1) & (alpha < C)) | ((y == 1) & (alpha > 0))
            i = int(np.flatnonzero(up)[np.argmax(minus_yG[up])])
            j = int(np.flatnonzero(low)[np.argmin(minus_yG[low])])
            gap = minus_yG[i] - minus_yG[j]
            if gap < self.tol:
                break
            curvature = max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
            d = gap / curvature                        # unconstrained optimal step
            d = min(d, C - alpha[i] if y[i] == 1 else alpha[i])
            d = min(d, C - alpha[j] if y[j] == -1 else alpha[j])
            alpha[i] += y[i] * d
            alpha[j] -= y[j] * d
            G += d * y * (K[:, i] - K[:, j])
            self.n_iter_ = it + 1
        minus_yG = -y * G
        free = (alpha > 1e-8) & (alpha < C - 1e-8)
        if free.any():
            b = float(minus_yG[free].mean())
        else:
            up = ((y == 1) & (alpha < C)) | ((y == -1) & (alpha > 0))
            low = ((y == -1) & (alpha < C)) | ((y == 1) & (alpha > 0))
            b = float((minus_yG[up].max() + minus_yG[low].min()) / 2)
        sv = alpha > 1e-8
        self.alpha_ = alpha
        self.support_ = np.flatnonzero(sv)
        self.support_vectors_ = X[sv]
        self.dual_coef_ = (alpha * y)[sv]              # alpha_i * y_i, as in scikit-learn
        self.intercept_ = b
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self._k(np.asarray(X, float), self.support_vectors_) @ self.dual_coef_ + self.intercept_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0, 1, -1)


# ---------------------------------------------------------------------------
# Margin geometry, the convex-hull view and standard-form quadratic programs
# ---------------------------------------------------------------------------

def distance_to_hyperplane(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Signed distance f(x) / ||w|| of each row of X to the hyperplane w.x + b = 0."""
    return (np.asarray(X, dtype=float) @ w + b) / np.linalg.norm(w)


def solve_qp(Q, c, G=None, h=None, A=None, beq=None, lb=None, ub=None, z0=None):
    """Minimize 1/2 z^T Q z + c^T z subject to G z <= h, A z = beq and lb <= z <= ub (Q positive semidefinite).

    A generic small-scale solver (SLSQP with analytic gradients). Returns the solution z.
    """
    from scipy.optimize import Bounds, minimize

    Q, c = np.asarray(Q, dtype=float), np.asarray(c, dtype=float)
    cons = []
    if G is not None:
        G, h = np.asarray(G, dtype=float), np.asarray(h, dtype=float)
        cons.append({"type": "ineq", "fun": lambda z: h - G @ z, "jac": lambda z: -G})
    if A is not None:
        A, beq = np.asarray(A, dtype=float), np.asarray(beq, dtype=float)
        cons.append({"type": "eq", "fun": lambda z: A @ z - beq, "jac": lambda z: A})
    bounds = None if lb is None and ub is None else Bounds(-np.inf if lb is None else lb, np.inf if ub is None else ub)
    z0 = np.zeros(len(c)) if z0 is None else z0
    res = minimize(lambda z: 0.5 * z @ Q @ z + c @ z, z0, jac=lambda z: Q @ z + c, constraints=cons,
                   bounds=bounds, method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000})
    return res.x


def max_margin_unit_norm(X: np.ndarray, y: np.ndarray):
    """The 'traditional' formulation: max r over (w, b, r) s.t. y_i (w.x_i + b) >= r and ||w|| = 1. Returns (w, b, r)."""
    from scipy.optimize import minimize

    X, y = np.asarray(X, dtype=float), _check_labels(y)
    d = X.shape[1]
    w0 = X[y > 0].mean(axis=0) - X[y < 0].mean(axis=0)
    w0 /= np.linalg.norm(w0)
    b0 = -w0 @ X.mean(axis=0)
    r0 = float((y * (X @ w0 + b0)).min())
    z0 = np.r_[w0, b0, r0]
    cons = [{"type": "ineq", "fun": lambda z: y * (X @ z[:d] + z[d]) - z[d + 1]},
            {"type": "eq", "fun": lambda z: z[:d] @ z[:d] - 1.0}]
    res = minimize(lambda z: -z[d + 1], z0, constraints=cons, method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000})
    return res.x[:d], float(res.x[d]), float(res.x[d + 1])


def hard_margin_qp(X: np.ndarray, y: np.ndarray):
    """min 1/2 ||w||^2 s.t. y_i (w.x_i + b) >= 1, as a standard-form QP in z = (w, b). Returns (w, b)."""
    X, y = np.asarray(X, dtype=float), _check_labels(y)
    n, d = X.shape
    Q = np.zeros((d + 1, d + 1))
    Q[:d, :d] = np.eye(d)
    G = -y[:, None] * np.hstack([X, np.ones((n, 1))])
    w0 = X[y > 0].mean(axis=0) - X[y < 0].mean(axis=0)
    z = solve_qp(Q, np.zeros(d + 1), G, -np.ones(n), z0=np.r_[w0 / (w0 @ w0) * 0.1, 0.0])
    return z[:d], float(z[d])


def closest_hull_points(Xpos: np.ndarray, Xneg: np.ndarray, upper: float = 1.0):
    """Closest pair of points between the (reduced) convex hulls of two classes.

    Minimize ||sum a_i x_i^+ - sum b_j x_j^-||^2 with a, b >= 0, sum a = sum b = 1 and a_i, b_j <= upper.
    upper = 1 gives the ordinary hulls; upper < 1 gives the reduced hulls of the soft-margin SVM.
    Returns (p_pos, p_neg, a, b).
    """
    Xpos, Xneg = np.asarray(Xpos, dtype=float), np.asarray(Xneg, dtype=float)
    m, k = len(Xpos), len(Xneg)
    D = np.vstack([Xpos, -Xneg])                  # row i of D scales the weight vector (a, b)
    Q = 2.0 * D @ D.T
    Aeq = np.zeros((2, m + k))
    Aeq[0, :m] = 1.0
    Aeq[1, m:] = 1.0
    z0 = np.r_[np.full(m, 1.0 / m), np.full(k, 1.0 / k)]
    z = solve_qp(Q, np.zeros(m + k), A=Aeq, beq=np.ones(2), lb=0.0, ub=upper, z0=z0)
    a, b = z[:m], z[m:]
    return a @ Xpos, b @ Xneg, a, b


def soft_margin_primal_qp(X: np.ndarray, y: np.ndarray, C: float):
    """Soft-margin SVM as a QP in z = (w, b, xi): 1/2 z^T Q z + c^T z s.t. G z <= h. Returns (w, b, xi)."""
    X, y = np.asarray(X, dtype=float), _check_labels(y)
    n, d = X.shape
    Q = np.zeros((d + 1 + n, d + 1 + n))
    Q[:d, :d] = np.eye(d)
    c = np.r_[np.zeros(d + 1), C * np.ones(n)]
    G = np.vstack([np.hstack([-y[:, None] * X, -y[:, None], -np.eye(n)]),
                   np.hstack([np.zeros((n, d + 1)), -np.eye(n)])])
    h = np.r_[-np.ones(n), np.zeros(n)]
    z0 = np.r_[np.zeros(d + 1), np.ones(n)]
    z = solve_qp(Q, c, G, h, z0=z0)
    return z[:d], float(z[d]), z[d + 1:]


def soft_margin_dual_qp(K: np.ndarray, y: np.ndarray, C: float):
    """The dual QP: min 1/2 a^T (y y^T * K) a - 1^T a s.t. 0 <= a <= C and y^T a = 0. Returns alpha."""
    y = _check_labels(y)
    n = len(y)
    Q = (y[:, None] * y[None, :]) * np.asarray(K, dtype=float)
    return solve_qp(Q, -np.ones(n), A=y[None, :], beq=np.zeros(1), lb=0.0, ub=C, z0=np.full(n, min(C, 1.0) * 0.01))
