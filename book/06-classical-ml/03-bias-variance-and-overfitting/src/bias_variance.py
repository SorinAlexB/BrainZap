"""Bias-variance decomposition by simulation (chapter 6.3).

We know the true function, so we can draw many training sets, refit the model
on each, and measure how its predictions at fixed test points scatter (variance)
and how far their average is from the truth (bias).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def target(x: np.ndarray) -> np.ndarray:
    """True regression function f(x) = sin(2*pi*x)."""
    return np.sin(2 * np.pi * x)


def draw_training_set(n: int, noise: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """n points with x ~ Uniform(0, 1) and y = f(x) + Normal(0, noise^2)."""
    x = rng.uniform(0, 1, n)
    return x, target(x) + rng.normal(0, noise, n)


def poly_fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray,
                     degree: int) -> np.ndarray:
    """Least-squares polynomial of the given degree, evaluated at x_eval.

    Inputs are mapped from [0, 1] to [-1, 1] first, which keeps the
    polynomial columns better conditioned than raw powers of x.
    """
    def design(x):
        return np.vander(2 * np.asarray(x) - 1, degree + 1, increasing=True)
    w, *_ = np.linalg.lstsq(design(x_train), y_train, rcond=None)
    return design(x_eval) @ w


@dataclass
class BiasVariance:
    """Results of one simulation, each averaged over the evaluation points."""
    bias2: float          # mean over x0 of (f(x0) - mean prediction)^2
    variance: float       # mean over x0 of the variance of the prediction
    noise: float          # sigma^2
    test_mse: float       # simulated E[(y0 - f_hat(x0))^2] with fresh noise
    predictions: np.ndarray  # shape (n_sims, len(x_eval))

    @property
    def total(self) -> float:
        """bias^2 + variance + noise: the decomposition's prediction of test_mse."""
        return self.bias2 + self.variance + self.noise


def simulate(fit_predict, n_train: int = 30, n_sims: int = 500, noise: float = 0.3,
             x_eval: np.ndarray | None = None, seed: int = 0) -> BiasVariance:
    """Estimate bias^2, variance and expected test MSE of a learning method.

    fit_predict(x_train, y_train, x_eval) must return predictions at x_eval.
    Each simulation draws a fresh training set; the test targets at x_eval get
    fresh noise that is independent of the training set.
    """
    rng = np.random.default_rng(seed)
    if x_eval is None:
        x_eval = np.linspace(0.05, 0.95, 50)
    preds = np.empty((n_sims, len(x_eval)))
    sq_err = np.empty((n_sims, len(x_eval)))
    f0 = target(x_eval)
    for s in range(n_sims):
        x, y = draw_training_set(n_train, noise, rng)
        preds[s] = fit_predict(x, y, x_eval)
        y0 = f0 + rng.normal(0, noise, len(x_eval))
        sq_err[s] = (y0 - preds[s]) ** 2
    mean_pred = preds.mean(axis=0)
    return BiasVariance(
        bias2=float(np.mean((f0 - mean_pred) ** 2)),
        variance=float(np.mean(preds.var(axis=0))),
        noise=noise ** 2,
        test_mse=float(sq_err.mean()),
        predictions=preds,
    )


def poly_method(degree: int):
    """Return a fit_predict function for a polynomial of the given degree."""
    def fit_predict(x, y, x_eval):
        return poly_fit_predict(x, y, x_eval, degree)
    return fit_predict


def train_and_test_error(degree: int, n_train: int = 30, noise: float = 0.3,
                         n_sims: int = 200, n_test: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Average training MSE and test MSE of a degree-d polynomial over many training sets.

    Test inputs are uniform on [0.05, 0.95], the same interior region that
    simulate() uses: right at the edges of the data, high-degree polynomials
    occasionally shoot off to huge values, and a few such fits would dominate the average.
    """
    rng = np.random.default_rng(seed)
    x_te = rng.uniform(0.05, 0.95, n_test)
    y_te = target(x_te) + rng.normal(0, noise, n_test)
    tr, te = [], []
    for _ in range(n_sims):
        x, y = draw_training_set(n_train, noise, rng)
        tr.append(np.mean((y - poly_fit_predict(x, y, x, degree)) ** 2))
        te.append(np.mean((y_te - poly_fit_predict(x, y, x_te, degree)) ** 2))
    return float(np.mean(tr)), float(np.mean(te))
