"""Inference for logistic regression: odds ratios, deviance, likelihood-ratio tests, IRLS (chapter 6.5)."""
from __future__ import annotations

import numpy as np
from scipy import stats

from logreg_scratch import fit_newton, hessian, log_loss_from_logits, sigmoid


def log_likelihood(X_raw: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    """Binomial log-likelihood at theta = (b, w): minus the summed log-loss."""
    X = np.column_stack([np.ones(len(X_raw)), np.asarray(X_raw, float)])
    return -float(np.sum(log_loss_from_logits(y, X @ theta)))


def deviance(X_raw: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    """D = -2 log L. For 0/1 outcomes the saturated model has log L = 0, so D is just this."""
    return -2.0 * log_likelihood(X_raw, y, theta)


def null_deviance(y: np.ndarray) -> float:
    """Deviance of the intercept-only model, whose fitted probability is mean(y)."""
    y = np.asarray(y, float)
    p = y.mean()
    return float(-2.0 * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def coef_covariance(X_raw: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Asymptotic covariance of the maximum-likelihood estimate: the inverse Hessian (C = inf)."""
    return np.linalg.inv(hessian(theta, X_raw, y, np.inf))


def odds_ratio_table(X_raw: np.ndarray, y: np.ndarray, theta: np.ndarray, level: float = 0.95):
    """Rows (odds ratio, lower, upper) per coefficient: exp of the Wald interval for each weight."""
    se = np.sqrt(np.diag(coef_covariance(X_raw, y, theta)))
    z = stats.norm.ppf(0.5 + level / 2)
    return np.exp(np.column_stack([theta, theta - z * se, theta + z * se]))


def likelihood_ratio_test(dev_reduced: float, dev_full: float, df: int):
    """(statistic, p-value): the drop in deviance is chi-square with df extra parameters under H0."""
    stat = dev_reduced - dev_full
    return stat, float(stats.chi2.sf(stat, df))


def aic(dev: float, n_params: int) -> float:
    """AIC = deviance + 2 * number of fitted parameters (intercept included)."""
    return dev + 2 * n_params


def mcfadden_r2(dev: float, dev_null: float) -> float:
    """1 - log L_model / log L_null."""
    return 1.0 - dev / dev_null


def irls_step(X_raw: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """One iteratively-reweighted-least-squares step.

    Build the working response z = X theta + (y - p) / s with weights s = p (1 - p), then solve
    the weighted least-squares problem of z on X. It lands exactly where one Newton step does.
    """
    X = np.column_stack([np.ones(len(X_raw)), np.asarray(X_raw, float)])
    p = sigmoid(X @ theta)
    s = p * (1 - p)
    z = X @ theta + (np.asarray(y, float) - p) / s
    XtS = X.T * s
    return np.linalg.solve(XtS @ X, XtS @ z)


def fit_irls(X_raw: np.ndarray, y: np.ndarray, n_iter: int = 25) -> np.ndarray:
    theta = np.zeros(np.asarray(X_raw).shape[1] + 1)
    for _ in range(n_iter):
        theta = irls_step(X_raw, y, theta)
    return theta
