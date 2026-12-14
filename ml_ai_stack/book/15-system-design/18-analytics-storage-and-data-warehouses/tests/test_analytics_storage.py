import math

import numpy as np
import pytest

from analytics_solutions import (add_region_dimension, add_weekend_query, best_sort_key, cube_cells, scd2_apply,
                                 scd2_as_of)
from analytics_storage import (ColumnStore, build_cube, bytes_in_place_insert, cube_can_answer, cube_insert, etl,
                               is_holiday, make_oltp, oracle_units, rle_runs, row_at, snowflake_product, sort_columns,
                               units_by_category_weekday)
import datetime as dt


@pytest.fixture(scope="module")
def world():
    oltp = make_oltp(seed=1, n_orders=2000)
    return oltp, etl(oltp)


def test_etl_drops_dirty_rows_and_matches_oracle(world):
    oltp, con = world
    n_oltp = oltp.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    n_fact = con.execute("SELECT COUNT(*) FROM fact_sales").fetchone()[0]
    assert 0 < n_oltp - n_fact < 0.05 * n_oltp
    assert units_by_category_weekday(con) == oracle_units(oltp)
    assert units_by_category_weekday(con, holidays_only=False) == oracle_units(oltp, holidays_only=False)
    assert {r[0] for r in con.execute("SHOW TABLES").fetchall()} == {"dim_customer", "dim_date", "dim_product", "dim_store", "fact_sales"}


def test_date_dimension_flags(world):
    _, con = world
    assert con.execute("SELECT COUNT(*) FROM dim_date").fetchone()[0] == 366
    assert con.execute("SELECT COUNT(*) FROM dim_date WHERE is_holiday").fetchone()[0] == 4
    assert is_holiday(dt.date(2024, 12, 25)) and not is_holiday(dt.date(2024, 12, 26))


def test_snowflake_equals_star(world):
    _, con = world
    snowflake_product(con)
    assert units_by_category_weekday(con, snowflake=True) == units_by_category_weekday(con)
    assert units_by_category_weekday(con, snowflake=True, holidays_only=False) == units_by_category_weekday(con, holidays_only=False)


def test_sorting_reduces_runs_and_preserves_rows(world):
    _, con = world
    f = con.execute("SELECT date_key, product_key, store_key, qty FROM fact_sales").fetch_df()
    cols = {c: f[c].to_numpy() for c in f.columns}
    s = sort_columns(cols, ["date_key", "product_key"])
    assert rle_runs(s["date_key"]) == len(set(cols["date_key"])) < rle_runs(cols["date_key"])
    assert rle_runs(s["product_key"]) < rle_runs(cols["product_key"])
    rows = lambda t: sorted(zip(*[t[c].tolist() for c in t]))
    assert rows(s) == rows(cols)
    assert rows({c: np.sort(v) for c, v in cols.items()}) != rows(cols)
    assert row_at(s, 0)[0] == min(cols["date_key"])


def test_rle_runs_edge_cases():
    assert rle_runs(np.array([])) == 0 and rle_runs(np.array([5])) == 1 and rle_runs(np.array([1, 1, 2, 2, 1])) == 3


def test_column_store_queries_through_flush_and_compaction():
    rng = np.random.default_rng(0)
    rows = [(float(d), float(rng.integers(0, 5)), float(rng.uniform(1, 10))) for d in rng.integers(0, 100, 600)]
    cs = ColumnStore(["day", "item", "amount"], "day")
    truth = lambda lo, hi, n: sum(r[2] for r in rows[:n] if lo <= r[0] <= hi)
    for r in rows[:400]:
        cs.insert(r)
    assert math.isclose(cs.sum_where("amount", (10, 40)), truth(10, 40, 400))      # buffer only
    cs.flush()
    for r in rows[400:]:
        cs.insert(r)
    assert math.isclose(cs.sum_where("amount", (10, 40)), truth(10, 40, 600))      # segment + buffer
    cs.flush(); cs.compact()
    assert len(cs.segments) == 1 and cs.n_rows() == 600
    assert math.isclose(cs.sum_where("amount", (10, 40)), truth(10, 40, 600))
    assert list(cs.segments[0]["day"]) == sorted(cs.segments[0]["day"])


def test_in_place_costs_far_more_than_buffering():
    assert bytes_in_place_insert(1000, 4, 8, 0) == 32000 and bytes_in_place_insert(1000, 4, 8, 1000) == 0
    cs = ColumnStore(["a", "b"], "a")
    for i in range(100):
        cs.insert((float(i), 1.0))
    cs.flush()
    assert cs.bytes_written == 100 * 2 * 8


def test_cube_rollups_incremental_and_scope(world):
    _, con = world
    f = con.execute("SELECT date_key, product_key, net_price FROM fact_sales").fetch_df()
    day = ((f.date_key // 100 % 100 - 1) * 31 + f.date_key % 100 - 1).to_numpy()   # a dense, collision-free index
    cube = build_cube(day, f.product_key.to_numpy(), f.net_price.to_numpy(), 12 * 31, 40)
    assert math.isclose(cube.sum(), f.net_price.sum())
    sql = dict(con.execute("SELECT product_key, SUM(net_price) FROM fact_sales GROUP BY 1").fetchall())
    per = cube.sum(axis=0)
    assert all(math.isclose(per[p], v, rel_tol=1e-9) for p, v in sql.items())
    c2 = cube.copy()
    cube_insert(c2, 5, 3, 7.5)
    assert math.isclose(c2.sum(), cube.sum() + 7.5) and int((c2 != cube).sum()) == 1
    assert cube_can_answer({"date", "product"}, {"date"}) and not cube_can_answer({"date", "product"}, {"region"})


def test_duckdb_cube_and_rollup_row_counts(world):
    _, con = world
    r = con.execute("SELECT date_key, product_key, SUM(net_price) FROM fact_sales GROUP BY CUBE (date_key, product_key)").fetchall()
    n_cells = con.execute("SELECT COUNT(*) FROM (SELECT DISTINCT date_key, product_key FROM fact_sales)").fetchone()[0]
    n_d = con.execute("SELECT COUNT(DISTINCT date_key) FROM fact_sales").fetchone()[0]
    n_p = con.execute("SELECT COUNT(DISTINCT product_key) FROM fact_sales").fetchone()[0]
    assert len(r) == n_cells + n_d + n_p + 1
    ro = con.execute("SELECT d.month, d.weekday, SUM(f.qty) FROM fact_sales f JOIN dim_date d USING (date_key) GROUP BY ROLLUP (d.month, d.weekday)").fetchall()
    assert len(ro) == 12 * 7 + 12 + 1


def test_solutions(world):
    _, con = world
    wk = add_weekend_query(con)
    assert len(wk) == 5 and all(u > 0 for _, u in wk)
    add_region_dimension(con)
    assert con.execute("SELECT COUNT(*) FROM revenue_by_customer_region").fetchone()[0] == 4
    h = scd2_apply([], 7, {"region": "north"}, 0)
    h = scd2_apply(h, 7, {"region": "south"}, 100)
    assert scd2_as_of(h, 7, 50) == {"region": "north"} and scd2_as_of(h, 7, 100) == {"region": "south"} and scd2_as_of(h, 8, 1) is None
    assert cube_cells([366, 40, 6, 200]) == 366 * 40 * 6 * 200 and cube_cells([2, 3], True) == 12
    f = world[1].execute("SELECT date_key, product_key, store_key, qty FROM fact_sales").fetch_df()
    key, total = best_sort_key({c: f[c].to_numpy() for c in f.columns}, [["date_key"], ["product_key"], ["store_key", "date_key"]])
    assert key in (["date_key"], ["product_key"], ["store_key", "date_key"]) and total > 0
