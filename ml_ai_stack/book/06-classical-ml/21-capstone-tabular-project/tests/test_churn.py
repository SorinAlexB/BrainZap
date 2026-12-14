import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, TunedThresholdClassifierCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from churn_project import (CATEGORICAL, ENGINEERED, NUMERIC, TARGET, add_features, best_threshold,
                           bootstrap_ci, expected_cost, make_churn_data, make_preprocessor, slice_report)
from churn_solutions import (best_of_many_optimism, calibrated_scores, leaky_vs_clean_cv,
                             paired_cv_difference, theoretical_threshold, thresholds_by_cost_ratio)


@pytest.fixture(scope="module")
def df():
    return make_churn_data(1500, seed=0)


def test_data_shape_determinism_and_signal(df):
    assert df.shape == (1500, 9) and set(df[TARGET].unique()) == {0, 1}
    pd.testing.assert_frame_equal(df, make_churn_data(1500, seed=0))
    assert not df.equals(make_churn_data(1500, seed=1))
    by = df.groupby("contract")[TARGET].mean()
    assert by["monthly"] > by["yearly"] > by["two_year"]
    assert 0.03 < df["usage_hours"].isna().mean() < 0.15
    new = df["tenure_months"] < 6
    assert df.loc[new, "usage_hours"].isna().mean() > df.loc[~new, "usage_hours"].isna().mean()


def test_preprocessor_fits_on_training_rows_only(df):
    train, other = df.iloc[:1000], df.iloc[1000:]
    prep = make_preprocessor().fit(train.drop(columns=TARGET))
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    imputer = prep.named_transformers_["num"].named_steps["impute"]
    assert np.allclose(imputer.statistics_[:5], np.nanmedian(train[NUMERIC].to_numpy(), axis=0))
    out = prep.transform(other.drop(columns=TARGET))
    assert out.shape[0] == len(other) and not np.isnan(np.asarray(out.todense() if hasattr(out, "todense") else out)).any()
    assert scaler.n_samples_seen_ == 1000


def test_preprocessor_handles_unseen_category(df):
    prep = make_preprocessor().fit(df.drop(columns=TARGET))
    row = df.drop(columns=TARGET).iloc[:1].copy()
    row["region"] = "mars"
    assert prep.transform(row).shape[0] == 1


def test_add_features(df):
    f = add_features(df)
    assert list(f.columns[-2:]) == ENGINEERED and len(f) == len(df)
    m = f[df["contract"] == "monthly"]
    assert np.allclose(m["monthly_excess_charge"], m["monthly_charge"] - 45)
    assert (f.loc[df["contract"] != "monthly", "monthly_excess_charge"] == 0).all()
    assert set(f["west_many_calls"].unique()) <= {0.0, 1.0}
    assert "west_many_calls" not in df.columns                      # input untouched


def test_expected_cost_by_hand():
    y = np.array([1, 1, 0, 0, 0])
    pred = np.array([1, 0, 1, 1, 0])                                # TP 1, FN 1, FP 2, TN 1
    assert expected_cost(y, pred) == pytest.approx((3 * 1 + 1 * 2) / 5)
    assert expected_cost(y, y) == 0.0


def test_best_threshold_matches_grid_brute_force():
    y, p = calibrated_scores(3000, seed=1)
    t, c = best_threshold(y, p)
    grid = np.linspace(0, 1, 2001)
    costs = [expected_cost(y, (p >= g).astype(int)) for g in grid]
    assert c <= min(costs) + 1e-12                                 # exact search is at least as good as the grid
    assert expected_cost(y, (p >= t).astype(int)) == pytest.approx(c)
    assert abs(t - 0.25) < 0.06                                     # calibrated: theory says 0.25


def test_best_threshold_matches_sklearn_tuning():
    y, p = calibrated_scores(2000, seed=2)
    t, c = best_threshold(y, p)
    X = p.reshape(-1, 1)
    tuned = TunedThresholdClassifierCV(LogisticRegression(), scoring=make_scorer(expected_cost, greater_is_better=False, response_method="predict"),
                                       cv=StratifiedKFold(5, shuffle=True, random_state=0), thresholds=np.linspace(0.02, 0.98, 97)).fit(X, y)
    assert abs(tuned.best_threshold_ - t) < 0.1


def test_slice_report_counts(df):
    rng = np.random.default_rng(0)
    scores = rng.random(len(df))
    rep = slice_report(df, df[TARGET].to_numpy(), scores, "region", 0.5)
    assert rep["n"].sum() == len(df)
    west = df["region"] == "west"
    assert rep.loc["west", "n"] == west.sum()
    assert rep.loc["west", "churn_rate"] == pytest.approx(df.loc[west, TARGET].mean())
    pred = scores[west] >= 0.5
    y = df.loc[west, TARGET].to_numpy()
    assert rep.loc["west", "recall"] == pytest.approx((pred & (y == 1)).sum() / (y == 1).sum())


def test_bootstrap_ci_contains_estimate_and_shrinks_with_n():
    y, p = calibrated_scores(400, seed=3)
    lo, hi = bootstrap_ci(roc_auc_score, y, p, n_boot=200, seed=0)
    assert lo < roc_auc_score(y, p) < hi
    y2, p2 = calibrated_scores(4000, seed=3)
    lo2, hi2 = bootstrap_ci(roc_auc_score, y2, p2, n_boot=200, seed=0)
    assert (hi2 - lo2) < (hi - lo)


def test_pipeline_cv_runs_end_to_end(df):
    X, y = df.drop(columns=TARGET), df[TARGET]
    pipe = Pipeline([("prep", make_preprocessor()), ("model", LogisticRegression(max_iter=1000))])
    out = paired_cv_difference(pipe, Pipeline([("prep", make_preprocessor()), ("model", LogisticRegression(C=1e-4, max_iter=1000))]),
                               X, y, RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=0))
    assert out["folds"] == 5 and out["mean"] > 0           # the barely-trained model is worse


# ---- exercise solutions ----

def test_theory_threshold_and_cost_ratio():
    assert theoretical_threshold(3, 1) == 0.25
    y, p = calibrated_scores(20000, seed=0)
    ts = thresholds_by_cost_ratio(y, p, [1, 3, 9])
    assert ts[0] > ts[1] > ts[2]
    assert ts[0] == pytest.approx(0.5, abs=0.05) and ts[2] == pytest.approx(0.1, abs=0.04)


def test_leaky_selection_inflates_cv():
    leaky, clean = leaky_vs_clean_cv(seed=0)
    assert leaky > 0.75 and abs(clean - 0.5) < 0.12


def test_best_of_many_is_optimistic():
    best, fresh = best_of_many_optimism(seed=0)
    assert best > 0.58 and abs(fresh - 0.5) < 0.05 and best > fresh + 0.08
