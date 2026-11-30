from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import KNNImputer, SimpleImputer

from data_cleaning import (COUNTRY_MAP, knn_impute, nan_euclidean, MedianImputer, clean_customers, iqr_bounds, is_missing_token,
                           make_customers, modified_z, normalize_text, parse_bool, parse_date,
                           parse_money, standardize)
from data_cleaning_solutions import (group_median_impute, missingness_report, parse_european_number,
                                     simulate_mar, winsorize)

DATA = Path(__file__).resolve().parent.parent / "data" / "customers_messy.csv"


def test_committed_csv_matches_generator():
    _, messy = make_customers()
    on_disk = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    assert on_disk.shape == messy.shape == (210, 9)
    assert (on_disk.to_numpy() == messy.to_numpy()).all()


def test_value_cleaners():
    assert all(is_missing_token(s) for s in [None, float("nan"), "", " N/A ", "unknown", "?"])
    assert not is_missing_token("0")
    assert normalize_text("  Ana   RUIZ ") == "ana ruiz"
    assert parse_money("$45,000.00") == 45000.0 and parse_money("23,400 EUR") == 23400.0
    assert parse_money("") is None and parse_money("-") is None
    assert parse_date("05 Sep 2023").isoformat() == "2023-09-05"
    assert parse_date("2023/07/28").isoformat() == "2023-07-28"
    assert parse_date("03-04-2023") is None                    # unknown format: refuse to guess
    assert standardize(" Portugal ", COUNTRY_MAP) == "PT" and standardize("Mars", COUNTRY_MAP) is None
    assert parse_bool("Y") is True and parse_bool("false") is False and parse_bool("maybe") is None


def test_clean_customers_recovers_truth():
    truth, messy = make_customers()
    before = messy.copy()
    clean = clean_customers(messy)
    pd.testing.assert_frame_equal(messy, before)
    assert len(clean) == len(truth) and clean["customer_id"].is_unique
    for col in ["name", "country", "signup_date", "churned"]:
        assert (clean[col] == truth[col]).all(), col
    assert (clean["plan"] == truth["plan"]).all()
    known = clean["age"].notna()
    assert (clean.loc[known, "age"] == truth.loc[known, "age"]).all()
    assert clean["age"].isna().sum() == 15                      # 8 missing + 4 sentinel + 3 typos
    assert clean["age"].between(0, 120).sum() == known.sum()
    k = clean["income"].notna()
    assert (clean.loc[k, "income"] == truth.loc[k, "income"]).all()


def test_iqr_bounds_and_modified_z():
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, np.nan])
    q1, q3 = np.percentile([1, 2, 3, 4, 5, 6, 7, 8], [25, 75])
    assert iqr_bounds(x) == pytest.approx((q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)))
    z = modified_z(np.array([1.0, 2.0, 3.0, 4.0, 100.0]))
    # median 3, MAD = median(|[-2,-1,0,1,97]|) = 1
    assert z == pytest.approx(0.6745 * np.array([-2, -1, 0, 1, 97]))


def test_median_imputer_matches_sklearn_and_uses_train_only():
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    x[rng.random(200) < 0.2] = np.nan
    train = np.arange(200) < 140
    mine = MedianImputer().fit(x[train]).transform(x)
    ref = SimpleImputer(strategy="median").fit(x[train].reshape(-1, 1)).transform(x.reshape(-1, 1))[:, 0]
    assert np.allclose(mine, ref)
    assert MedianImputer().fit(x[train]).median_ == pytest.approx(np.nanmedian(x[train]))


def test_mean_imputation_shrinks_variance_by_missing_fraction():
    rng = np.random.default_rng(2)
    x = rng.normal(size=100_000)
    m = 0.3
    obs = np.where(rng.random(x.size) < m, np.nan, x)
    filled = np.where(np.isnan(obs), np.nanmean(obs), obs)
    frac = np.isnan(obs).mean()
    assert np.var(filled) / np.nanvar(obs) == pytest.approx(1 - frac, rel=1e-3)


def test_parse_european_number():
    assert parse_european_number("1.234,56") == pytest.approx(1234.56)
    assert parse_european_number("12,5") == 12.5
    assert parse_european_number("-3") == -3.0
    assert parse_european_number("N/A") is None
    assert parse_european_number("abc") is None


def test_missingness_report():
    raw = pd.read_csv(DATA)
    rep = missingness_report(raw)
    assert rep.loc["age", "nan"] == raw["age"].isna().sum()
    assert rep.loc["age", "tokens"] == (raw["age"].str.strip().str.lower() == "unknown").sum() > 0
    assert rep.loc["customer_id", "fraction"] == 0
    assert set(rep.columns) == {"nan", "tokens", "fraction"}


def test_winsorize_uses_training_quantiles():
    x = np.arange(100, dtype=float)
    is_train = x < 50
    out = winsorize(x, is_train, 0.1, 0.9)
    lo, hi = np.quantile(x[:50], [0.1, 0.9])
    assert out.min() == pytest.approx(lo) and out.max() == pytest.approx(hi)
    assert np.isnan(winsorize(np.array([1.0, np.nan, 3.0]), np.array([True, True, True]))[1])


def test_group_median_impute():
    v = np.array([1.0, 3.0, np.nan, 10.0, 30.0, np.nan, np.nan])
    g = np.array(["a", "a", "a", "b", "b", "b", "c"])
    out = group_median_impute(v, g, np.ones(7, dtype=bool))
    assert out[2] == 2.0 and out[5] == 20.0
    assert out[6] == pytest.approx(np.nanmedian(v))             # unseen group falls back
    res = simulate_mar()
    assert abs(res["group_median_fill"] - res["true_mean"]) < 300
    assert res["true_mean"] - res["overall_median_fill"] > 3_000


def test_knn_impute_matches_sklearn():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 4))
    X[:, 1] += X[:, 0]
    X[rng.random(X.shape) < 0.15] = np.nan
    X[np.isnan(X).all(axis=1)] = 0.0
    for k in (1, 3, 5):
        assert np.allclose(knn_impute(X, k), KNNImputer(n_neighbors=k).fit_transform(X), atol=1e-12)


def test_nan_euclidean_scales_by_shared_columns():
    a = np.array([1.0, np.nan, 3.0, 4.0])
    b = np.array([2.0, 5.0, np.nan, 6.0])
    # shared columns 0 and 3: squared diffs 1 and 4; scale 4 / 2
    assert np.isclose(nan_euclidean(a, b), np.sqrt(4 / 2 * 5))
    assert np.isnan(nan_euclidean(np.array([1.0, np.nan]), np.array([np.nan, 2.0])))
