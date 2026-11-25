from pathlib import Path

import pandas as pd
import pytest

from pandas_from_scratch import align_add, group_aggregate, hash_join, melt_rows, read_csv_rows, select
from pandas_essentials_solutions import outer_join, prior_spend, product_summary, revenue_share_by_city

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture
def rows():
    return read_csv_rows(DATA / "orders.csv"), read_csv_rows(DATA / "customers.csv")


@pytest.fixture
def frames():
    return pd.read_csv(DATA / "orders.csv"), pd.read_csv(DATA / "customers.csv")


def test_read_csv_rows_matches_pandas(rows, frames):
    orders, _ = rows
    df, _ = frames
    assert len(orders) == len(df)
    assert [r["unit_price"] for r in orders] == df["unit_price"].tolist()
    assert all(isinstance(r["order_id"], int) for r in orders)


def test_select_matches_boolean_mask(rows, frames):
    orders, _ = rows
    df, _ = frames
    mine = [r["order_id"] for r in select(orders, lambda r: r["quantity"] >= 2)]
    assert mine == df.loc[df["quantity"] >= 2, "order_id"].tolist()


def test_group_aggregate_matches_groupby(rows, frames):
    orders, _ = rows
    df, _ = frames
    mine = group_aggregate(orders, "product", "quantity", sum)
    assert mine == df.groupby("product")["quantity"].sum().to_dict()
    assert list(mine) == sorted(mine)


def test_group_aggregate_drops_missing_keys():
    rows = [{"k": "a", "v": 1}, {"k": None, "v": 5}, {"k": "a", "v": 2}]
    assert group_aggregate(rows, "k", "v", sum) == {"a": 3}
    df = pd.DataFrame(rows)
    assert df.groupby("k")["v"].sum().to_dict() == {"a": 3}


@pytest.mark.parametrize("how", ["inner", "left"])
def test_hash_join_matches_merge(rows, frames, how):
    orders, customers = rows
    df, cust = frames
    mine = hash_join(orders, customers, on="customer_id", how=how)
    ref = df.merge(cust, on="customer_id", how=how)
    assert len(mine) == len(ref)
    assert [r["order_id"] for r in mine] == ref["order_id"].tolist()
    assert [r["city"] for r in mine] == [None if pd.isna(c) else c for c in ref["city"]]


def test_hash_join_duplicate_keys_multiply():
    left = [{"k": 1, "a": "x"}, {"k": 1, "a": "y"}]
    right = [{"k": 1, "b": 1}, {"k": 1, "b": 2}, {"k": 1, "b": 3}]
    assert len(hash_join(left, right, "k")) == 6
    with pytest.raises(ValueError):
        hash_join(left, right, "k", how="cross")


def test_hash_join_suffixes_clashing_columns():
    out = hash_join([{"k": 1, "v": 1}], [{"k": 1, "v": 2}], "k")
    assert out == [{"k": 1, "v_x": 1, "v_y": 2}]
    ref = pd.DataFrame([{"k": 1, "v": 1}]).merge(pd.DataFrame([{"k": 1, "v": 2}]), on="k")
    assert list(ref.columns) == ["k", "v_x", "v_y"]


def test_melt_rows_matches_pandas():
    wide = [{"day": "Mon", "coffee": 12, "tea": 5}, {"day": "Tue", "coffee": 9, "tea": 7}]
    mine = melt_rows(wide, "day", ["coffee", "tea"], "product", "cups")
    ref = pd.DataFrame(wide).melt(id_vars="day", var_name="product", value_name="cups")
    assert mine == ref.to_dict("records")


def test_align_add_matches_series_addition():
    a, b = {"a": 1.0, "b": 2.0}, {"b": 10.0, "c": 20.0}
    ref = (pd.Series(a) + pd.Series(b)).to_dict()
    mine = align_add(a, b)
    assert mine.keys() == ref.keys()
    for k in mine:
        assert (mine[k] is None and pd.isna(ref[k])) or mine[k] == ref[k]


def test_exercise1_alignment():
    s = pd.Series([1, 2, 3], index=[0, 1, 2]) + pd.Series([1, 2, 3], index=[1, 2, 3])
    assert s.isna().tolist() == [True, False, False, True]
    assert s[1] == 3 and s[2] == 5
    b = pd.Series([1, 2, 3], index=[1, 2, 3])
    assert (pd.Series([1, 2, 3]) + b.to_numpy()).tolist() == [2, 4, 6]


def test_product_summary(frames):
    df, _ = frames
    s = product_summary(df)
    assert s.loc["coffee", "mean_quantity"] == pytest.approx(7 / 4)
    assert s.loc["coffee", "customers"] == 4          # customers 1, 2, 3, 4
    assert s.loc["tea", "customers"] == 3             # customers 1, 2, 6


def test_revenue_share_by_city(frames):
    df, cust = frames
    share = revenue_share_by_city(df, cust)
    assert share.sum() == pytest.approx(1.0)
    total = (df["quantity"] * df["unit_price"]).sum()
    assert share["unknown"] == pytest.approx(5.6 / total)
    assert share["Lisbon"] == pytest.approx(38.5 / total)


def test_outer_join_matches_pandas(rows, frames):
    orders, customers = rows
    df, cust = frames
    mine = outer_join(orders, customers, "customer_id")
    ref = df.merge(cust, on="customer_id", how="outer")
    assert len(mine) == len(ref) == 11
    assert sorted(r["customer_id"] for r in mine) == sorted(ref["customer_id"].tolist())
    eli = [r for r in mine if r["customer_id"] == 5]
    assert eli[0]["order_id"] is None and eli[0]["name"] == "Eli"


def test_prior_spend_matches_brute_force(frames):
    df, _ = frames
    before = df.copy()
    out = prior_spend(df)
    pd.testing.assert_frame_equal(df, before)          # input untouched
    for _, r in out.iterrows():
        earlier = df[(df["customer_id"] == r["customer_id"]) &
                     ((df["date"] < r["date"]) | ((df["date"] == r["date"]) & (df["order_id"] < r["order_id"])))]
        expected = round(float((earlier["quantity"] * earlier["unit_price"]).sum()), 2)
        assert r["prior_spend"] == pytest.approx(expected)
    assert out.loc[out["order_id"] == 101, "prior_spend"].item() == 0
