"""Reference solutions for the chapter 6.21 exercises.

Exercise 1 (threshold theory). Flag a customer when the expected cost of flagging,
(1 - p) * c_FP, is at most the expected cost of not flagging, p * c_FN. That gives
p >= c_FP / (c_FN + c_FP): 0.25 for costs 3 and 1. It holds only if p is calibrated
(among customers scored p, a fraction p churn); the measured optimum on real
out-of-fold scores wanders around it.

Exercise 2 (leakage by feature selection). Picking the "best" columns using all
labels and then cross-validating lets the labels leak into every fold, so pure-noise
columns look predictive (AUC well above 0.5). Putting the selection inside the
Pipeline refits it on each training fold and the score falls back to about 0.5.

Exercise 3 (paired comparison). Repeated CV with the same splitter gives the same
folds to both models, so the fold-by-fold differences cancel the shared difficulty
of each fold. The standard deviation of those differences is a better scale for a
gain than the standard deviation of either score; it is still optimistic because
folds share training rows.

Exercise 4 (cost ratio). As c_FN grows relative to c_FP the optimal threshold
c_FP/(c_FN + c_FP) falls: with a costlier miss you accept more false alarms.

Exercise 5 (best-of-many optimism). Try many models that have no signal. The best
cross-validated score among them is above 0.5 purely by selection; the same model on
fresh rows is back at 0.5. This is why the tuned CV score is not the number to report.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import make_pipeline

from churn_project import best_threshold


def theoretical_threshold(cost_fn: float, cost_fp: float) -> float:
    """Threshold on a calibrated probability that minimizes expected cost."""
    return cost_fp / (cost_fn + cost_fp)


def calibrated_scores(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Scores p ~ Uniform(0, 1) and labels y ~ Bernoulli(p): perfectly calibrated by construction."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(size=n)
    return (rng.random(n) < p).astype(int), p


def leaky_vs_clean_cv(seed: int = 0, n: int = 100, p: int = 500, k: int = 10) -> tuple[float, float]:
    """Mean CV AUC on pure-noise data when top-k features are chosen on all the data (leaky)
    versus inside the pipeline (clean). Returns (leaky, clean)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = rng.integers(0, 2, n)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    X_sel = SelectKBest(f_classif, k=k).fit_transform(X, y)                    # uses every label
    leaky = cross_val_score(LogisticRegression(), X_sel, y, cv=cv, scoring="roc_auc").mean()
    pipe = make_pipeline(SelectKBest(f_classif, k=k), LogisticRegression())
    clean = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc").mean()
    return float(leaky), float(clean)


def paired_cv_difference(model_a, model_b, X, y, cv, scoring: str = "roc_auc") -> dict:
    """Fold-by-fold score difference a - b on identical folds."""
    a = cross_validate(model_a, X, y, cv=cv, scoring=scoring)["test_score"]
    b = cross_validate(model_b, X, y, cv=cv, scoring=scoring)["test_score"]
    d = a - b
    return {"mean": float(d.mean()), "std": float(d.std(ddof=1)), "wins": int((d > 0).sum()), "folds": len(d)}


def thresholds_by_cost_ratio(y_true: np.ndarray, scores: np.ndarray, ratios, cost_fp: float = 1.0) -> list[float]:
    """Cost-minimizing threshold for each ratio c_FN / c_FP."""
    return [best_threshold(y_true, scores, cost_fn=r * cost_fp, cost_fp=cost_fp)[0] for r in ratios]


def best_of_many_optimism(n_models: int = 30, seed: int = 0, n: int = 120, p: int = 40) -> tuple[float, float]:
    """Many no-signal models (logistic regression on a random 3-column subset). Returns the
    best cross-validated AUC among them and the same model's AUC on 5000 fresh rows."""
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(n, p)), rng.integers(0, 2, n)
    X_new, y_new = rng.normal(size=(5000, p)), rng.integers(0, 2, 5000)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    best_score, best_cols = -1.0, None
    for _ in range(n_models):
        cols = rng.choice(p, 3, replace=False)
        s = cross_val_score(LogisticRegression(), X[:, cols], y, cv=cv, scoring="roc_auc").mean()
        if s > best_score:
            best_score, best_cols = s, cols
    from sklearn.metrics import roc_auc_score
    fit = LogisticRegression().fit(X[:, best_cols], y)
    return float(best_score), float(roc_auc_score(y_new, fit.predict_proba(X_new[:, best_cols])[:, 1]))
