import random

import duckdb
import pandas as pd
import pytest

from sql_scratch import (CUSTOMERS, ORDERS, as_rows, group_by, inner_join, left_join,
                         make_shop_db, select, where)
from sql_solutions import (BIGGEST_ORDER, FANOUT_FIXED, FANOUT_WRONG, MONTHLY_ORDERS,
                           NO_ORDERS, NULL_CHECKS, NULL_PREDICTIONS, SPEND_PREV_30D,
                           add_tickets, biggest_order_python, spend_prev_30d_python)

CUST = as_rows(["id", "name", "country", "signup_date"], CUSTOMERS)
ORD = as_rows(["id", "customer_id", "order_date", "amount"], ORDERS)


def test_db_contents():
    con = make_shop_db()
    assert con.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == len(CUSTOMERS)
    assert con.execute("SELECT SUM(amount) FROM orders").fetchone()[0] == 469.0


def test_where_select():
    con = make_shop_db()
    ours = select(where(ORD, lambda r: r["customer_id"] == 1), ["id", "amount"])
    ref = as_rows(["id", "amount"], con.execute("SELECT id, amount FROM orders WHERE customer_id = 1 ORDER BY id"))
    assert ours == ref


def test_inner_join_matches_sqlite():
    con = make_shop_db()
    ours = inner_join(ORD, CUST, "customer_id", "id", right_prefix="c_")
    ref = con.execute("""SELECT o.id, c.name FROM orders o JOIN customers c ON c.id = o.customer_id""").fetchall()
    assert sorted((r["id"], r["c_name"]) for r in ours) == sorted(ref)


def test_left_join_keeps_unmatched_and_null_keys_never_match():
    out = left_join(CUST, ORD, "id", "customer_id")
    fay = [r for r in out if r["name"] == "Fay"]
    assert len(fay) == 1 and fay[0]["r_id"] is None
    assert len(out) == len(ORD) + 1
    left = [{"k": None}, {"k": 1}]
    right = [{"k": None, "v": "a"}, {"k": 1, "v": "b"}]
    assert len(inner_join(left, right, "k", "k")) == 1


def test_random_joins_match_duckdb():
    rng = random.Random(0)
    left = [{"k": rng.choice([1, 2, 3, None]), "x": i} for i in range(40)]
    right = [{"k": rng.choice([1, 2, 4, None]), "y": i} for i in range(30)]
    # nullable Int64 so that None becomes SQL NULL (a float NaN is a value, not NULL, in DuckDB)
    L = pd.DataFrame(left).astype({"k": "Int64"})
    R = pd.DataFrame(right).astype({"k": "Int64"})
    n_inner = duckdb.sql("SELECT COUNT(*) FROM L JOIN R ON L.k = R.k").fetchall()[0][0]
    n_left = duckdb.sql("SELECT COUNT(*) FROM L LEFT JOIN R ON L.k = R.k").fetchall()[0][0]
    assert len(inner_join(left, right, "k", "k")) == n_inner
    assert len(left_join(left, right, "k", "k")) == n_left


def test_group_by_matches_sqlite():
    con = make_shop_db()
    ours = group_by(ORD, "customer_id", {"n": ("count_star", "id"), "n_amt": ("count", "amount"),
                                         "total": ("sum", "amount"), "avg": ("avg", "amount"),
                                         "mx": ("max", "amount"), "mn": ("min", "amount")})
    ref = con.execute("""SELECT customer_id, COUNT(*), COUNT(amount), SUM(amount), AVG(amount),
                                MAX(amount), MIN(amount)
                         FROM orders GROUP BY customer_id ORDER BY customer_id""").fetchall()
    assert [tuple(r.values()) for r in ours] == ref
    by_country = group_by(CUST, "country", {"n": ("count_star", "id")})
    ref2 = con.execute("SELECT country, COUNT(*) FROM customers GROUP BY country ORDER BY country").fetchall()
    assert [tuple(r.values()) for r in by_country] == ref2
    with pytest.raises(ValueError):
        group_by(ORD, "customer_id", {"x": ("median", "amount")})


def test_monthly_and_no_orders():
    con = make_shop_db()
    got = con.execute(MONTHLY_ORDERS).fetchall()
    df = pd.DataFrame(ORDERS, columns=["id", "cid", "day", "amount"])
    df["month"] = df["day"].str[:7]
    ref = df.groupby("month").agg(n=("id", "size"), total=("amount", "sum"))
    assert got == [(m, int(r.n), float(r.total)) for m, r in ref.iterrows()]
    assert con.execute(NO_ORDERS).fetchall() == []          # Fay signed up on 2024-04-01
    con.execute("INSERT INTO customers VALUES (7, 'Gus', 'UK', '2024-03-30')")
    assert con.execute(NO_ORDERS).fetchall() == [("Gus",)]


def test_null_predictions():
    con = make_shop_db()
    for name, sql in NULL_CHECKS.items():
        assert con.execute(sql).fetchone()[0] == NULL_PREDICTIONS[name], name


def test_biggest_order():
    con = make_shop_db()
    assert con.execute(BIGGEST_ORDER).fetchall() == biggest_order_python(ORDERS)
    assert biggest_order_python(ORDERS)[0] == (1, 112, 51.0)
    tie = [(1, 9, "2024-01-02", 5.0), (2, 9, "2024-01-01", 5.0)]
    assert biggest_order_python(tie) == [(9, 2, 5.0)]


def test_fanout():
    con = make_shop_db()
    add_tickets(con)
    wrong = {r[0]: r[1:] for r in con.execute(FANOUT_WRONG)}
    fixed = {r[0]: r[1:] for r in con.execute(FANOUT_FIXED)}
    assert wrong["Ana"] == (298.0, 8)
    assert fixed["Ana"] == (149.0, 2) and fixed["Chen"] == (190.0, 1) and fixed["Fay"] == (None, 0)


def test_spend_prev_30d():
    con = make_shop_db()
    assert con.execute(SPEND_PREV_30D).fetchall() == spend_prev_30d_python(ORDERS)
    rng = random.Random(1)
    extra = [(200 + i, rng.randint(1, 3), f"2024-05-{rng.randint(1, 28):02d}", float(rng.randint(1, 9)))
             for i in range(30)]
    con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", extra)
    assert con.execute(SPEND_PREV_30D).fetchall() == spend_prev_30d_python(ORDERS + extra)


def test_left_join_with_empty_right_table_needs_column_names():
    left = [{"k": 1}, {"k": 2}]
    with pytest.raises(ValueError):
        left_join(left, [], "k", "k")
    out = left_join(left, [], "k", "k", right_prefix="r_", right_columns=["k", "v"])
    assert out == [{"k": 1, "r_k": None, "r_v": None}, {"k": 2, "r_k": None, "r_v": None}]
