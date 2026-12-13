"""Monotonic constraints for a credit-style risk model (chapter 6.12, histogram boosting section)."""
from __future__ import annotations

import numpy as np


def make_credit(n: int = 4000, seed: int = 0):
    """Columns: debt_ratio, income (in 10k), age. Risk truly rises with debt and falls with income. Debt above 2 is rare
    (about 2% of applicants) and, by bad luck of a small sample, those few applicants look safer than their neighbours."""
    r = np.random.default_rng(seed)
    debt = np.where(r.random(n) < 0.98, r.gamma(3.0, 0.2, n), r.uniform(2.0, 3.0, n))
    income = r.lognormal(1.2, 0.4, n)
    age = r.uniform(20, 70, n)
    z = -2.2 + 2.2 * debt - 0.8 * np.log(income) + 0.0 * age
    p = 1 / (1 + np.exp(-z))
    y = (r.random(n) < p).astype(int)
    rare = debt > 2.0
    y[rare] = (r.random(rare.sum()) < 0.55).astype(int)          # the sparse region: noisy labels, mean below the truth
    return np.c_[debt, income, age], y


def monotone_violations(predict_proba, X: np.ndarray, col: int, direction: int, grid: np.ndarray, n_rows: int = 200,
                        tol: float = 1e-12) -> float:
    """Share of sampled rows for which varying only column `col` over `grid` moves the predicted risk the wrong way
    somewhere. direction=+1: risk must not fall as the column rises; -1: must not rise."""
    rows = X[:n_rows]
    bad = 0
    for row in rows:
        probe = np.repeat(row[None, :], len(grid), axis=0)
        probe[:, col] = grid
        d = np.diff(predict_proba(probe)[:, 1]) * direction
        bad += bool((d < -tol).any())
    return bad / len(rows)
