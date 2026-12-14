import numpy as np
import pytest
import scipy.stats as st

from sklearn.ensemble import HistGradientBoostingClassifier

from drift_monitor import bin_proportions, quantile_edges
from drift_solutions import (chi2_drift, diagnose, ess_curve, recall_estimate_sd, domain_classifier_auc, drifted_features, exercise1_psi_by_hand,
                             psi_as_symmetric_kl)


def test_exercise1():
    assert exercise1_psi_by_hand() == pytest.approx(0.1 * np.log(0.4 / 0.5) * -1 + 0.1 * np.log(1.5))
    assert exercise1_psi_by_hand() == pytest.approx(0.06286, abs=1e-4)


def test_symmetric_kl_identity():
    rng = np.random.default_rng(0)
    ref, new = rng.normal(size=3000), rng.normal(0.4, 1.2, 3000)
    e = quantile_edges(ref)
    p, q = bin_proportions(ref, e), bin_proportions(new, e)
    from drift_monitor import psi_from_proportions
    assert psi_as_symmetric_kl(p, q) == pytest.approx(psi_from_proportions(p, q), rel=1e-3)


def test_chi2_matches_scipy():
    a, b = np.array([50, 30, 20]), np.array([30, 30, 40])
    stat, dof = chi2_drift(a, b)
    s, p, d, _ = st.chi2_contingency(np.vstack([a, b]), correction=False)
    assert stat == pytest.approx(s) and dof == d == 2


def test_bonferroni_controls_false_alarms_and_finds_drift():
    rng = np.random.default_rng(1)
    false = sum(bool(drifted_features(rng.normal(size=(500, 20)), rng.normal(size=(500, 20))))
                for _ in range(200))
    assert false / 200 < 0.12
    ref = rng.normal(size=(1000, 5))
    new = rng.normal(size=(1000, 5))
    new[:, 3] += 0.5
    assert drifted_features(ref, new) == [3]


def test_domain_classifier_auc():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=(1000, 3))
    assert domain_classifier_auc(ref, rng.normal(size=(1000, 3))) == pytest.approx(0.5, abs=0.05)
    shifted = rng.normal(size=(1000, 3)) + np.array([1.0, 0, 0])
    assert domain_classifier_auc(ref, shifted) > 0.75


def test_domain_classifier_needs_nonlinearity_for_a_correlation_flip():
    rng = np.random.default_rng(0)
    ref = rng.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], 3000)
    new = rng.multivariate_normal([0, 0], [[1, -0.8], [-0.8, 1]], 3000)
    # no single column differs
    assert all(st.ks_2samp(ref[:, j], new[:, j]).pvalue > 0.01 for j in range(2))
    assert domain_classifier_auc(ref, new) == pytest.approx(0.5, abs=0.05)             # linear: blind
    nonlinear = domain_classifier_auc(ref, new, model=HistGradientBoostingClassifier(random_state=0))
    assert nonlinear > 0.7


def test_recall_estimate_sd_falls_with_the_audit_rate():
    sds = [recall_estimate_sd(r, 25) for r in (0.01, 0.05)]
    assert sds[1] < sds[0] and sds[1] < 0.6 * sds[0]


def test_ess_curve_decreases_and_matches_the_gaussian_formula():
    e = ess_curve([0.0, 1.0, 2.0], n=3000)
    assert e[0] > 2800 and e[0] > e[1] > e[2]
    assert e[2] < 0.1 * 3000 and e[1] == pytest.approx(3000 * np.exp(-1.0), rel=0.35)


def test_diagnose_the_three_worlds():
    rng = np.random.default_rng(0)

    def mix(n, share):
        g = (rng.random(n) < share).astype(float)
        x = rng.normal(size=n)
        return np.c_[x, g], np.where(g == 1, 3 + 0.5 * x, 1 + 2.0 * x) + rng.normal(0, 0.5, n)
    (Xr, yr), (Xn, yn) = mix(3000, 0.3), mix(3000, 0.8)
    assert diagnose(Xr, yr, Xn, yn) == "reweight"

    def line(n, slope):
        x = rng.normal(size=(n, 1))
        return x, slope * x[:, 0] + 0.3 * rng.normal(size=n)
    (Xr, yr), (Xn, yn) = line(3000, 2.0), line(3000, -2.0)
    assert diagnose(Xr, yr, Xn, yn) == "retrain on new labels"

    def artefact(n, on):
        x1 = rng.normal(size=n)
        y = x1 + 0.3 * rng.normal(size=n)
        x2 = (y + 3 if on else 0) + 0.2 * rng.normal(size=n)
        return np.c_[x1, x2], y
    (Xr, yr), (Xn, yn) = artefact(3000, True), artefact(3000, False)
    assert diagnose(Xr, yr, Xn, yn) == "drop feature"
    assert diagnose(Xr, yr, *artefact(3000, True)) == "no action"
