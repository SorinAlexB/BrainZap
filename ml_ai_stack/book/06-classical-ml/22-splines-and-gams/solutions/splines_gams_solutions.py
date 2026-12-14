"""Reference solutions for the chapter 6.22 exercises.

Exercise 1 (written). A cubic spline with K interior knots: the truncated power basis has the intercept,
x, x^2, x^3 and K truncated cubics, so K + 4 parameters. A natural cubic spline with K knots including the
two boundary knots is linear beyond them, which removes the x^2 and x^3 terms and the last two truncated
cubics' freedom: K parameters with the intercept (K - 1 basis columns plus the constant). For the same
number of interior knots the natural spline has 4 fewer parameters, spent where the data are thinnest.

Exercise 2 (`edge_error`). The Runge function 1/(1 + 25 x^2) on [-1, 1] sampled at equally spaced points:
a high-degree polynomial interpolates the points but oscillates near the ends.

Exercise 3 (`hinge_basis`). A degree-1 truncated power basis, (x - k)_+, spans the same space as the
degree-1 B-splines, so the two fits are identical.

Exercise 4 (`press_choose_degree`). The leave-one-out residual of a linear smoother is e_i / (1 - h_ii)
(chapter 3.18), so the PRESS score for every polynomial degree needs one fit per degree, not n.

Exercise 5 (`poisson_pspline`). Penalized IRLS for a Poisson response with log link: working weights
w = mu and working response z = eta + (y - mu) / mu.

Exercise 6 (`backfit_iterations`). Backfitting converges more slowly as the predictors become more
correlated, because the components compete for the same signal.
"""
from __future__ import annotations

import numpy as np

from gam_scratch import PSplineTerm, backfit
from spline_basis import fit_ols, poly_basis, predict_ols, truncated_power_basis


def edge_error(degree: int, n_points: int = 21) -> float:
    """Max |fit - truth| over a fine grid for a least-squares polynomial of the given degree (Runge function)."""
    x = np.linspace(-1, 1, n_points)
    f = lambda z: 1.0 / (1.0 + 25.0 * z ** 2)
    beta = fit_ols(poly_basis(x, degree), f(x))
    grid = np.linspace(-1, 1, 801)
    return float(np.max(np.abs(predict_ols(beta, poly_basis(grid, degree)) - f(grid))))


def hinge_basis(x, knots) -> np.ndarray:
    """Columns x and (x - k)_+ for each knot: a continuous piecewise-linear regression basis."""
    return truncated_power_basis(x, knots, degree=1)


def press_choose_degree(x, y, max_degree: int = 10) -> tuple[int, dict[int, float]]:
    """Polynomial degree with the smallest leave-one-out (PRESS) error, from one fit per degree."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = (x - x.mean()) / x.std()
    scores = {}
    for d in range(1, max_degree + 1):
        D = np.column_stack([np.ones(len(z)), poly_basis(z, d)])
        Q, _ = np.linalg.qr(D)
        h = np.sum(Q ** 2, axis=1)
        e = y - Q @ (Q.T @ y)
        scores[d] = float(np.mean((e / (1 - h)) ** 2))
    return min(scores, key=scores.get), scores


def poisson_pspline(x, y, n_basis: int = 10, lam: float = 1.0, n_iter: int = 50) -> tuple[PSplineTerm, np.ndarray]:
    """Penalized Poisson regression with a P-spline term (log link). Returns (term, coefficients)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    term = PSplineTerm(n_basis).fit(x)
    D = np.column_stack([np.ones(len(x)), term.basis(x)])
    P = np.zeros((D.shape[1], D.shape[1]))
    P[1:, 1:] = lam * term.penalty_
    beta = np.zeros(D.shape[1])
    beta[0] = np.log(y.mean())
    for _ in range(n_iter):
        eta = D @ beta
        mu = np.exp(eta)
        z = eta + (y - mu) / mu
        new = np.linalg.solve(D.T @ (D * mu[:, None]) + P, D.T @ (mu * z))
        if np.max(np.abs(new - beta)) < 1e-10:
            beta = new
            break
        beta = new
    return term, beta


def backfit_iterations(rho: float, n: int = 300, seed: int = 0) -> int:
    """Backfitting sweeps needed when the two predictors have correlation rho."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 2))
    X = np.column_stack([z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]])
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0, 0.2, n)
    return backfit(X, y, n_basis=8, lam=0.1, max_iter=2000, tol=1e-8)[2]
