"""Reference solutions for the chapter 2.12 exercises.

Exercise 1. df = dx^T A x + x^T A dx + b^T dx = (2 A x + b)^T dx for symmetric A,
  so grad f = 2 A x + b. Setting it to zero: x* = -(1/2) A^{-1} b. It is the
  minimizer because the Hessian 2A is positive definite.

Exercise 2. d tr(X^T X A) = tr(dX^T X A) + tr(X^T dX A).
  First term: tr(A^T X^T dX) (T2). Second: tr(A X^T dX) (T3).
  So df = tr((A^T + A) X^T dX) = tr(B dX) with B = (A + A^T) X^T, and
  grad = B^T = X (A + A^T).

Exercise 3. grad f = 2 X^T (X w - y) + 2 lam w. Zero gradient:
  (X^T X + lam I) w = X^T y, which has a unique solution for lam > 0.

Exercise 4. Each row r contributes -(1/n) y_r . log softmax(z_r), whose gradient in z_r
  is (softmax(z_r) - y_r)/n (chapter identity). Rows do not interact, so stacking gives
  (softmax(Z) - Y)/n.

Exercise 5. Let P = Sigma^{-1}. d log det Sigma = tr(P dSigma).
  d (x^T Sigma^{-1} x) = -x^T P dSigma P x = -tr(P x x^T P dSigma). Summing over examples,
  dl = -(n/2) tr(P dSigma) + (1/2) tr(P S P dSigma). Both P and P S P are symmetric, so
  grad l = -(n/2) P + (1/2) P S P. Setting it to zero and multiplying by Sigma on both
  sides: n Sigma = S, so Sigma_hat = S / n (the biased sample covariance about mu).
"""
from __future__ import annotations

import numpy as np


def quadratic_grad(x, A, b) -> np.ndarray:
    return 2 * np.asarray(A) @ np.asarray(x) + np.asarray(b)


def quadratic_minimizer(A, b) -> np.ndarray:
    return -0.5 * np.linalg.solve(np.asarray(A, dtype=float), np.asarray(b, dtype=float))


def trace_xtxa_grad(X, A) -> np.ndarray:
    A = np.asarray(A)
    return np.asarray(X) @ (A + A.T)


def ridge_grad(w, X, y, lam: float) -> np.ndarray:
    X = np.asarray(X)
    return 2 * X.T @ (X @ w - y) + 2 * lam * np.asarray(w)


def _row_softmax(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def batch_cross_entropy(Z, labels) -> float:
    Z = np.asarray(Z, dtype=float)
    P = _row_softmax(Z)
    return float(-np.mean(np.log(P[np.arange(len(labels)), labels])))


def batch_cross_entropy_grad(Z, labels) -> np.ndarray:
    Z = np.asarray(Z, dtype=float)
    n, k = Z.shape
    Y = np.eye(k)[np.asarray(labels)]
    return (_row_softmax(Z) - Y) / n


def _scatter(X, mu):
    D = np.asarray(X, dtype=float) - np.asarray(mu, dtype=float)
    return D.T @ D


def gaussian_loglik(Sigma, X, mu) -> float:
    """Log-likelihood without the -(n d / 2) log(2 pi) constant."""
    n = np.asarray(X).shape[0]
    S = _scatter(X, mu)
    sign, logdet = np.linalg.slogdet(Sigma)
    return float(-0.5 * n * logdet - 0.5 * np.trace(np.linalg.solve(Sigma, S)))


def gaussian_loglik_grad(Sigma, X, mu) -> np.ndarray:
    n = np.asarray(X).shape[0]
    P = np.linalg.inv(Sigma)
    return -0.5 * n * P + 0.5 * P @ _scatter(X, mu) @ P


def covariance_mle(X, mu) -> np.ndarray:
    return _scatter(X, mu) / np.asarray(X).shape[0]
