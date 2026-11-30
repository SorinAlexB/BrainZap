import numpy as np
import pandas as pd
from patsy.contrasts import Poly
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from factor_coding import (consolidate_levels, poly_coding, poly_contrasts, sum_coding,
                           treatment_coding)


def one_factor(seed=0, n=400):
    rng = np.random.default_rng(seed)
    g = rng.choice(["basic", "plus", "pro", "team"], n, p=[0.4, 0.3, 0.2, 0.1])
    mean = {"basic": 10.0, "plus": 12.0, "pro": 15.0, "team": 9.0}
    y = np.array([mean[k] for k in g]) + rng.normal(0, 1, n)
    return g, y


def fit(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, X @ beta


def test_treatment_coefficients_are_group_mean_differences():
    g, y = one_factor()
    X, others = treatment_coding(g, baseline="basic")
    beta, _ = fit(X, y)
    means = pd.Series(y).groupby(g).mean()
    assert np.isclose(beta[0], means["basic"])
    for b, lev in zip(beta[1:], others):
        assert np.isclose(b, means[lev] - means["basic"])


def test_predictions_identical_under_treatment_sum_and_other_baselines():
    g, y = one_factor(1)
    preds = [fit(treatment_coding(g, "basic")[0], y)[1], fit(treatment_coding(g, "pro")[0], y)[1],
             fit(sum_coding(g)[0], y)[1]]
    assert np.allclose(preds[0], preds[1]) and np.allclose(preds[0], preds[2])
    b1 = fit(treatment_coding(g, "basic")[0], y)[0]
    b2 = fit(treatment_coding(g, "pro")[0], y)[0]
    assert not np.allclose(b1, b2)


def test_sum_coding_coefficients_are_deviations_from_mean_of_means():
    g, y = one_factor(2)
    X, levels = sum_coding(g)
    beta, _ = fit(X, y)
    means = pd.Series(y).groupby(g).mean()
    assert np.isclose(beta[0], means.mean())
    for b, lev in zip(beta[1:], levels):
        assert np.isclose(b, means[lev] - means.mean())
    assert np.isclose(-beta[1:].sum(), means[sorted(set(g))[-1]] - means.mean())


def test_poly_contrasts_match_patsy_and_are_orthonormal():
    for k in (3, 4, 5):
        C = poly_contrasts(k)
        ref = Poly().code_without_intercept(list(range(k))).matrix
        assert np.allclose(np.abs(C), np.abs(ref))
        assert np.allclose(C.T @ C, np.eye(k - 1))
        assert np.allclose(C.sum(axis=0), 0)


def test_poly_coding_equivalent_to_dummies():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 4, 300)
    y = np.array([1.0, 2.5, 3.0, 7.0])[codes] + rng.normal(0, 0.3, 300)
    X_poly = poly_coding(codes, 4)
    X_dum = treatment_coding(codes)[0]
    assert np.allclose(fit(X_poly, y)[1], fit(X_dum, y)[1])


def test_ordinal_codes_follow_the_given_order():
    enc = OrdinalEncoder(categories=[["low", "medium", "high"]])
    codes = enc.fit_transform(np.array([["high"], ["low"], ["medium"]])).ravel()
    assert codes.tolist() == [2.0, 0.0, 1.0]


def _zip_data(seed=0, n=1500, n_lev=60):
    rng = np.random.default_rng(seed)
    z = rng.integers(0, n_lev, n)
    eff = rng.normal(0, 1.0, n_lev)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = 2 + 1.0 * x1 - 0.5 * x2 + eff[z] + rng.normal(0, 1, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "zip": z, "y": y})


def test_consolidation_gives_five_groups_and_lowers_cv_rmse():
    df = _zip_data()
    mp = consolidate_levels(df["zip"], df["y"] - df["y"].mean(), 5)
    assert sorted(set(mp.values())) == [0, 1, 2, 3, 4] and len(mp) == 60
    sizes = np.bincount(list(mp.values()))
    assert sizes.max() - sizes.min() <= 1
    err = {"none": [], "grouped": []}
    for tr, te in KFold(5, shuffle=True, random_state=0).split(df):
        a, b = df.iloc[tr], df.iloc[te]
        base = LinearRegression().fit(a[["x1", "x2"]], a["y"])
        err["none"].append(np.mean((b["y"] - base.predict(b[["x1", "x2"]])) ** 2))
        res = a["y"] - base.predict(a[["x1", "x2"]])
        grp = consolidate_levels(a["zip"], res, 5)
        enc = OneHotEncoder(handle_unknown="ignore").fit(a["zip"].map(grp).to_frame())

        def M(d):
            return np.hstack([d[["x1", "x2"]].to_numpy(), enc.transform(d["zip"].map(grp).fillna(2).astype(int).to_frame()).toarray()])
        m2 = LinearRegression().fit(M(a), a["y"])
        err["grouped"].append(np.mean((b["y"] - m2.predict(M(b))) ** 2))
    assert np.sqrt(np.mean(err["grouped"])) < 0.85 * np.sqrt(np.mean(err["none"]))
