import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from monotone_credit import make_credit, monotone_violations

GRID = np.linspace(0, 3, 61)


def _fit(cst):
    X, y = make_credit()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0, monotonic_cst=cst).fit(Xtr, ytr), Xte, yte


def test_unconstrained_model_violates_monotonicity_on_debt():
    m, Xte, _ = _fit(None)
    assert monotone_violations(m.predict_proba, Xte, 0, 1, GRID) > 0.5


def test_constrained_model_is_monotone_on_a_grid_in_both_constrained_columns():
    m, Xte, _ = _fit([1, -1, 0])
    assert monotone_violations(m.predict_proba, Xte, 0, 1, GRID) == 0.0
    assert monotone_violations(m.predict_proba, Xte, 1, -1, np.linspace(1, 8, 50)) == 0.0


def test_constraint_costs_little_accuracy():
    free, Xte, yte = _fit(None)
    mono, _, _ = _fit([1, -1, 0])
    assert roc_auc_score(yte, mono.predict_proba(Xte)[:, 1]) > roc_auc_score(yte, free.predict_proba(Xte)[:, 1]) - 0.02


def test_violation_checker_detects_a_decreasing_function_and_a_constant_one():
    X = np.zeros((10, 2))
    dec = lambda P: np.c_[1 - P[:, 0], P[:, 0]]       # risk = P[:,0] rises: ok for +1
    inc = lambda P: np.c_[P[:, 0], 1 - P[:, 0]]       # risk falls: violates +1
    g = np.linspace(0, 1, 5)
    assert monotone_violations(dec, X, 0, 1, g) == 0.0 and monotone_violations(inc, X, 0, 1, g) == 1.0
    const = lambda P: np.full((len(P), 2), 0.5)
    assert monotone_violations(const, X, 0, 1, g) == 0.0


def test_make_credit_has_a_sparse_high_debt_region_with_lower_risk_than_truth():
    X, y = make_credit()
    rare = X[:, 0] > 2.0
    assert 0.01 < rare.mean() < 0.04 and y[rare].mean() < 0.7
