"""Reference solutions for the chapter 5.9 exercises.

Exercise 2 (by hand). Table [[40, 10], [5, 45]], rows = rater A, columns = rater B, N = 100:
p_o = (40 + 45) / 100 = 0.85. A says class 0 for 50 items and class 1 for 50; B says 0 for 45
and 1 for 55. p_e = 0.5 * 0.45 + 0.5 * 0.55 = 0.50. kappa = (0.85 - 0.50) / (1 - 0.50) = 0.70.

Exercise 3 (prevalence). Both tables have 90% raw agreement.
Balanced classes [[45, 5], [5, 45]]: p_e = 0.5, kappa = (0.9 - 0.5) / 0.5 = 0.80.
Rare class     [[90, 5], [5, 0]]:   p_e = 0.95 * 0.95 + 0.05 * 0.05 = 0.905,
kappa = (0.9 - 0.905) / (1 - 0.905) = -0.053: the raters agree no better than chance on the rare class.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_quality import (COUNTRY_CODES, Check, in_range, in_set, matches, not_null, references,
                          unique)


def customer_checks() -> list[Check]:
    """Checks that catch every fault injected by make_tables into the customers table."""
    return [unique("customer_id"), not_null("email"), in_range("age", 18, 100),
            in_set("country", set(COUNTRY_CODES)), matches("email", r"[^@\s]+@[^@\s]+\.[a-z]+")]


def kappa_from_table(table) -> float:
    """Cohen's kappa from a confusion table (rows = rater A, columns = rater B)."""
    t = np.asarray(table, dtype=float)
    n = t.sum()
    p_o = np.trace(t) / n
    p_e = float((t.sum(axis=1) / n) @ (t.sum(axis=0) / n))
    return (p_o - p_e) / (1 - p_e)


def prevalence_paradox() -> tuple[np.ndarray, np.ndarray]:
    """Two tables with the same raw agreement (0.90) and very different kappa."""
    return np.array([[45, 5], [5, 45]]), np.array([[90, 5], [5, 0]])


def asymmetric_noise_experiment(rate: float = 0.5, seed: int = 0) -> dict[str, float]:
    """Flip a fraction `rate` of the training labels of digit 4 to digit 9 (class-conditional
    noise), and compare with the same *number* of flips spread uniformly over all classes.
    Returns the recall on digit 4 and overall test accuracy for both."""
    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    rng = np.random.default_rng(seed)
    fours = np.flatnonzero(y_tr == 4)
    flip4 = rng.choice(fours, int(rate * len(fours)), replace=False)
    y_asym = y_tr.copy()
    y_asym[flip4] = 9
    n_flips = len(flip4)
    flip_any = rng.choice(len(y_tr), n_flips, replace=False)
    y_sym = y_tr.copy()
    y_sym[flip_any] = (y_sym[flip_any] + rng.integers(1, 10, n_flips)) % 10

    def fit_eval(labels):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300)).fit(X_tr, labels)
        pred = m.predict(X_te)
        return float((pred[y_te == 4] == 4).mean()), float((pred == y_te).mean())

    r_a, acc_a = fit_eval(y_asym)
    r_s, acc_s = fit_eval(y_sym)
    return {"recall4_asymmetric": r_a, "accuracy_asymmetric": acc_a,
            "recall4_symmetric": r_s, "accuracy_symmetric": acc_s, "flips": n_flips}


def dawid_skene_binary(ratings: np.ndarray, n_iter: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """EM for binary labels from several annotators (Dawid & Skene 1979).

    ratings[i, r] in {0, 1}. Returns (posterior P(y_i = 1), sensitivity per annotator,
    specificity per annotator, prior P(y = 1)).
    E-step: posterior from the prior and each annotator's current error rates.
    M-step: re-estimate prior, sensitivities and specificities from the posteriors.
    """
    ratings = np.asarray(ratings)
    q = ratings.mean(axis=1)                                   # start from the vote share
    eps = 1e-6
    for _ in range(n_iter):
        prior = float(np.clip(q.mean(), eps, 1 - eps))
        sens = np.clip((q[:, None] * ratings).sum(axis=0) / q.sum(), eps, 1 - eps)
        spec = np.clip(((1 - q)[:, None] * (1 - ratings)).sum(axis=0) / (1 - q).sum(), eps, 1 - eps)
        log_odds = (np.log(prior / (1 - prior))
                    + (ratings * np.log(sens / (1 - spec)) + (1 - ratings) * np.log((1 - sens) / spec)).sum(axis=1))
        q = 1 / (1 + np.exp(-log_odds))
    return q, sens, spec, prior
