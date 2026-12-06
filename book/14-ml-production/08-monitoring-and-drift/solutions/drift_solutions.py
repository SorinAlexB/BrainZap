"""Solutions to the exercises of chapter 14.8."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from drift_monitor import kl_divergence, ks_pvalue, ks_statistic, psi_from_proportions


def exercise1_psi_by_hand() -> float:
    """Reference shares (0.5, 0.3, 0.2), new shares (0.4, 0.3, 0.3).
    PSI = (0.4-0.5) ln(0.4/0.5) + 0 + (0.3-0.2) ln(0.3/0.2)
        = 0.1 * 0.22314 + 0.1 * 0.40547 = 0.06286, which is "stable" (< 0.1)."""
    return psi_from_proportions(np.array([0.5, 0.3, 0.2]), np.array([0.4, 0.3, 0.3]))


def psi_as_symmetric_kl(p_ref: np.ndarray, p_new: np.ndarray) -> float:
    """PSI equals KL(new || ref) + KL(ref || new).

    Proof: (a - e) ln(a/e) = a ln(a/e) + e ln(e/a); sum over bins."""
    return kl_divergence(p_new, p_ref) + kl_divergence(p_ref, p_new)


def chi2_drift(ref_counts: np.ndarray, new_counts: np.ndarray) -> tuple[float, int]:
    """Pearson chi-square statistic and degrees of freedom for the 2 x k table
    of category counts (reference row, new row), without continuity correction.
    Expected count of a cell = row total * column total / grand total."""
    table = np.vstack([ref_counts, new_counts]).astype(float)
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
    stat = float(((table - expected) ** 2 / expected).sum())
    return stat, table.shape[1] - 1


def drifted_features(ref: np.ndarray, new: np.ndarray, alpha: float = 0.05) -> list[int]:
    """Columns whose two-sample KS test rejects at the Bonferroni level alpha / d.

    With d independent no-drift features and a per-feature level alpha, the chance
    of at least one false alarm is 1 - (1 - alpha)^d (0.64 for d = 20); dividing
    alpha by d keeps it at most alpha (union bound)."""
    d = ref.shape[1]
    return [j for j in range(d)
            if ks_pvalue(ks_statistic(ref[:, j], new[:, j]), len(ref), len(new)) < alpha / d]


def domain_classifier_auc(ref: np.ndarray, new: np.ndarray, seed: int = 0, model=None) -> float:
    """Train a classifier to tell reference rows (label 0) from new rows (label 1)
    and return its cross-validated AUC. About 0.5 means the two samples look alike;
    near 1 means a model can tell them apart, so the inputs have drifted.

    The default `LogisticRegression` is linear: it detects shifts of a mean or a
    scale it can separate with a line, but is blind to a change in the correlation
    between features when both windows are centred alike (a correlation flip from
    +0.8 to -0.8 gives AUC about 0.5, because the signal is in the product x1*x2).
    Pass a nonlinear model such as `HistGradientBoostingClassifier` to catch it.
    A detector can only find differences that its model class can represent."""
    X = np.vstack([ref, new])
    y = np.r_[np.zeros(len(ref)), np.ones(len(new))]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    clf = LogisticRegression() if model is None else model
    p = cross_val_predict(clf, X[order], y[order], cv=5, method="predict_proba")[:, 1]
    return float(roc_auc_score(y[order], p))


# Exercise 6 -----------------------------------------------------------------

def windowed_rate_of_change(totals: list[float]) -> list[float]:
    """Exercise 6. Per-window increases of a running total: [t1 - t0, t2 - t1, ...].

    The first window's increase is its own value (the total starts at 0). A total that
    goes down is a counter reset (a restart), so the increase is taken as the new value."""
    out, prev = [], 0.0
    for t in totals:
        out.append(t - prev if t >= prev else t)
        prev = t
    return out


# Exercises 7 to 9 (Steps 9 to 12) -----------------------------------------------------

_SCENARIO = {}


def _fraud_scenario():
    """The fraud simulation of Step 10, built once: live data and the flag of the old model."""
    if not _SCENARIO:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from selective_labels import make_transactions
        rng = np.random.default_rng(0)
        Xo, yo = make_transactions(20000, rng, pattern_b=False)
        old = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=8, random_state=0).fit(Xo, yo)
        X, y = make_transactions(50000, rng, pattern_b=True)
        s = old.predict_proba(X)[:, 1]
        _SCENARIO.update(y=y, flagged=s >= np.quantile(s, 0.92))
    return _SCENARIO["y"], _SCENARIO["flagged"]


def recall_estimate_sd(audit_rate: float, repetitions: int = 30) -> float:
    """Exercise 7. Standard deviation of the inverse-weighted recall estimate over repeated audit draws.

    The estimate is a ratio of two weighted counts. Its spread falls roughly as 1 / sqrt(rate): four times the
    audit rate halves it, because the unflagged frauds are seen through the audit sample alone.
    """
    from selective_labels import audit_sample, ht_recall_precision
    y, flagged = _fraud_scenario()
    est = []
    for seed in range(repetitions):
        lab, pi = audit_sample(flagged, audit_rate, np.random.default_rng(1000 + seed))
        est.append(ht_recall_precision(y, flagged, lab, pi)[0])
    return float(np.std(est))


def ess_curve(shifts: list[float], n: int = 3000, seed: int = 0) -> list[float]:
    """Exercise 8. Effective sample size of classifier-estimated importance weights for N(0,1) -> N(s,1).

    For these Gaussians the true weights are exp(s x - s^2/2), whose second moment grows like exp(s^2), so
    the effective size falls like n / exp(s^2): about 37% of n at s = 1, 2% at s = 2. Below a tenth of the
    sample, collect data from the new region, clip the weights or coarsen the question instead of reweighting.
    """
    from covariate_reweight import density_ratio_weights, effective_sample_size
    rng = np.random.default_rng(seed)
    return [effective_sample_size(density_ratio_weights(rng.normal(0, 1, (n, 1)), rng.normal(s, 1, (n, 1))))
            for s in shifts]


def diagnose(X_ref: np.ndarray, y_ref: np.ndarray, X_new: np.ndarray, y_new: np.ndarray) -> str:
    """Exercise 9. One of "no action", "reweight", "retrain on new labels", "drop feature" (regression targets).

    Rule: fit a linear model on the reference data. If its error on the new labels is not much worse (< 1.5x),
    do nothing. If removing one feature lowers the new-label error by more than half, drop it. Otherwise, if
    the inputs cannot be told apart (domain AUC < 0.6) the rule itself changed: retrain on new labels; if they
    can, reweight. Limits: with a linear domain classifier a shift only in a variance goes unseen (AUC near 0.5),
    and a rule change combined with a feature quirk would need both fixes, while the rule returns only one.
    """
    from sklearn.linear_model import LinearRegression

    def mse(cols, Xa, ya, Xb, yb):
        return float(np.mean((yb - LinearRegression().fit(Xa[:, cols], ya).predict(Xb[:, cols])) ** 2))

    all_cols = list(range(X_ref.shape[1]))
    err_ref, err_new = mse(all_cols, X_ref, y_ref, X_ref, y_ref), mse(all_cols, X_ref, y_ref, X_new, y_new)
    if err_new < 1.5 * err_ref:
        return "no action"
    for j in all_cols:
        rest = [c for c in all_cols if c != j]
        if rest and mse(rest, X_ref, y_ref, X_new, y_new) < 0.5 * err_new:
            return "drop feature"
    if domain_classifier_auc(X_ref, X_new) < 0.6:
        return "retrain on new labels"
    return "reweight"
