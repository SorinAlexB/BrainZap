"""Reference solutions for the chapter 6.17 exercises.

Exercise 1 (limits of the z-score). With the population standard deviation s
(divisor n), no value can have |z| larger than sqrt(n - 1). Proof: let a = (x_1 -
mean)^2. The other n - 1 deviations sum to -(x_1 - mean), so by Cauchy-Schwarz
a <= (n - 1) * sum_{i>1} (x_i - mean)^2 = (n - 1)(n s^2 - a), hence a <= (n - 1) s^2.
The bound is reached by one value M and n - 1 zeros. For n <= 10, sqrt(n - 1) <= 3,
so the rule "|z| > 3" can never flag anything in a sample of 10 or fewer points
(this is why the 10-value example in the chapter had no flags).

Exercise 2 (isolation score). s = 2 ** (-h / c(psi)). At h = c(psi) the score is
exactly 1/2, at h = c(psi)/2 it is 2 ** -0.5 = 0.707, at h = 0 it is 1, and as the
path grows to its maximum psi - 1 it falls to 2 ** (-(psi - 1) / c(psi)), about 3e-8
for psi = 256: practically 0.

Exercise 3 (Mahalanobis as whitening). Write Sigma = L L^T (Cholesky). Then
(x - mu)^T Sigma^-1 (x - mu) = ||L^-1 (x - mu)||^2: Mahalanobis distance is the
ordinary Euclidean norm after rotating and rescaling the data to identity covariance.

Exercise 4 (threshold). To accept a false-alarm rate c on normal data, use the
(1 - c) quantile of the scores of held-out normal points as the threshold. The
achieved rate on fresh normal data is close to c up to sampling error of about
sqrt(c (1 - c) / n).

Exercise 5 (group anomalies and k). On 400 standard normal points plus a tight
group of 15 anomalies at (6, 6) with sd 0.15, LOF with k <= 14 sees the group as a
normal dense cluster. Mean LOF of the group and ROC-AUC / AP by k (seed 0):
  k=5: 1.11, 0.49, 0.05    k=10: 1.03, 0.35, 0.03    k=14: 1.00, 0.29, 0.03
  k=15: 1.29, 0.89, 0.18   k=20: 2.64, 1.00, 0.84    k=30: 4.44, 1.00, 1.00
Once k exceeds the size of the group, its members' neighbourhoods include ordinary
points and their density looks low. Rule of thumb: k must be larger than the biggest
group of points you want to call anomalous, and small enough that a neighbourhood
stays inside a normal cluster.
"""
from __future__ import annotations

import numpy as np

from anomaly_scratch import LocalOutlierFactor, average_path_length, average_precision, roc_auc


def max_zscore_bound(n: int) -> float:
    """Exercise 1: largest possible |z| (population std) in a sample of n points."""
    return float(np.sqrt(n - 1))


def extreme_sample(n: int, magnitude: float = 1.0) -> np.ndarray:
    """Exercise 1: the sample that attains the bound: one value `magnitude`, the rest 0."""
    x = np.zeros(n)
    x[0] = magnitude
    return x


def isolation_score(mean_path: float, psi: int) -> float:
    """Exercise 2: isolation-forest score 2 ** (-h / c(psi))."""
    return float(2.0 ** (-mean_path / float(average_path_length(psi))))


def whitened_squared_norm(X: np.ndarray) -> np.ndarray:
    """Exercise 3: squared Mahalanobis distance as the squared norm of the whitened data."""
    X = np.asarray(X, float)
    diff = X - X.mean(axis=0)
    L = np.linalg.cholesky(np.cov(X, rowvar=False))
    white = np.linalg.solve(L, diff.T).T
    return (white ** 2).sum(axis=1)


def false_alarm_threshold(normal_scores: np.ndarray, rate: float) -> float:
    """Exercise 4: score threshold with about `rate` of normal points above it."""
    return float(np.quantile(normal_scores, 1.0 - rate))


def group_anomaly_lof(k_values: list[int], seed: int = 0) -> list[tuple[int, float, float, float]]:
    """Exercise 5: (k, mean LOF of the anomalous group, ROC-AUC, AP) for each k."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 1, (400, 2)), rng.normal([6, 6], 0.15, (15, 2))])
    y = np.r_[np.zeros(400), np.ones(15)]
    rows = []
    for k in k_values:
        lof = LocalOutlierFactor(k).fit(X).lof_
        rows.append((k, float(lof[y == 1].mean()), roc_auc(y, lof), average_precision(y, lof)))
    return rows
