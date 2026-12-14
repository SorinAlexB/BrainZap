"""Reference solutions for the chapter 6.23 exercises.

Exercise 1 (written). Count parameters for K classes and p features. LDA: (K - 1) priors, K p means and
p (p + 1) / 2 for the shared covariance. QDA: the same priors and means but K p (p + 1) / 2 covariance
numbers. For p = 20 and K = 3 that is 60 + 210 = 270 numbers for LDA and 60 + 630 = 690 for QDA, which is why
QDA needs far more data per class.

Exercise 2 (`lda_boundary_normal`). Between classes 0 and 1 the scores are equal where
(mu_1 - mu_0)' S^-1 x = const, a hyperplane whose normal is S^-1 (mu_1 - mu_0): the Fisher direction.

Exercise 3 (`gaussian_naive_bayes_scores`). Gaussian naive Bayes is QDA with diagonal covariances.

Exercise 4 (`shrunk_covariance_lda`). Replace the pooled covariance S by (1 - a) S + a (tr S / p) I.
Shrinking stabilizes the inverse when p is close to n.

Exercise 5 (written). The LDA score difference is delta_1 - delta_0 = x' S^-1 (mu_1 - mu_0) + c + log(pi_1/pi_0),
so the boundary is the hyperplane where x' w = -c - log(pi_1/pi_0) with w = S^-1 (mu_1 - mu_0). Lowering pi_1
from 0.5 to 0.1 adds log(0.1/0.9) = -2.2 to the score difference, which moves the boundary toward class 1 by
2.2 / ||w|| along w: the rare class gets a smaller region. Ignoring the prior hurts when the deployment mix
differs from the training mix, or when the costs of the two errors are unequal.

Exercise 6 (written). Both models are sensitive to outliers: LDA through the class means and covariance,
which large outliers pull strongly; logistic regression through points far on the wrong side, whose loss grows
only linearly in the margin, so it is usually somewhat more robust than LDA when the Gaussian assumption fails.
"""
from __future__ import annotations

import numpy as np

from discriminant_scratch import DiscriminantModel, lda_fit


def lda_boundary_normal(model: DiscriminantModel) -> np.ndarray:
    """Normal vector S^-1 (mu_1 - mu_0) of the two-class LDA boundary."""
    return np.linalg.solve(model.covariances, model.means[1] - model.means[0])


def gaussian_naive_bayes_scores(X_train, y_train, X) -> np.ndarray:
    """Log prior plus the sum of per-feature Gaussian log densities, using ML variances (divisor n_k)."""
    X_train, y_train, X = np.asarray(X_train, float), np.asarray(y_train), np.asarray(X, float)
    out = []
    for c in np.unique(y_train):
        Xc = X_train[y_train == c]
        mu, var = Xc.mean(axis=0), Xc.var(axis=0)
        ll = -0.5 * np.sum(np.log(2 * np.pi * var) + (X - mu) ** 2 / var, axis=1)
        out.append(np.log(len(Xc) / len(X_train)) + ll)
    return np.column_stack(out)


def shrunk_covariance_lda(X, y, shrinkage: float) -> DiscriminantModel:
    """LDA whose pooled covariance is pulled toward a scaled identity by the given amount in [0, 1]."""
    m = lda_fit(X, y)
    S = m.covariances
    p = S.shape[0]
    m.covariances = (1 - shrinkage) * S + shrinkage * np.trace(S) / p * np.eye(p)
    return m
