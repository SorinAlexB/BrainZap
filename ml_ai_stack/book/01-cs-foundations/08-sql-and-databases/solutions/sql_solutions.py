"""Reference solutions for the chapter 1.8 exercises.

Exercise 2 (predictions, SQLite prints true as 1 and false as 0):
NULL = NULL -> NULL; NULL IS NULL -> 1; 1 OR NULL -> 1; 0 AND NULL -> 0;
0 OR NULL -> NULL; COUNT(country) -> 5 (Eli's NULL is skipped); COUNT(*) -> 6;
the NOT IN query returns 0 rows: for every id, `id NOT IN (5, NULL)` is either
false (id = 5) or unknown (id <> 5 AND id <> NULL), never true.

Exercise 4. Ana has 4 orders and 2 tickets. Joining both to her customer row
produces 4 x 2 = 8 rows, so SUM(amount) counts each order twice (298.0
instead of 149.0) and COUNT(t.id) counts each ticket 4 times (8 instead of 2).
Aggregating each table per customer first makes every join one-to-one.

Exercise 5. If the frame included the current row, the feature for an order
would contain that order's own amount: the target leaks into the feature.
"""
from __future__ import annotations

import sqlite3
from datetime import date

MONTHLY_ORDERS = """
    SELECT strftime('%Y-%m', order_date) AS month, COUNT(*) AS n_orders, SUM(amount) AS total
    FROM orders
    GROUP BY month
    ORDER BY month
"""

NO_ORDERS = """
    SELECT c.name
    FROM customers c LEFT JOIN orders o ON o.customer_id = c.id
    WHERE c.signup_date < '2024-04-01' AND o.id IS NULL
    ORDER BY c.name
"""

NULL_CHECKS = {
    "NULL = NULL": "SELECT NULL = NULL",
    "NULL IS NULL": "SELECT NULL IS NULL",
    "1 OR NULL": "SELECT 1 OR NULL",
    "0 AND NULL": "SELECT 0 AND NULL",
    "0 OR NULL": "SELECT 0 OR NULL",
    "COUNT(country)": "SELECT COUNT(country) FROM customers",
    "COUNT(*)": "SELECT COUNT(*) FROM customers",
    "NOT IN rows": "SELECT COUNT(*) FROM customers WHERE id NOT IN (SELECT 5 UNION SELECT NULL)",
}

NULL_PREDICTIONS = {
    "NULL = NULL": None, "NULL IS NULL": 1, "1 OR NULL": 1, "0 AND NULL": 0,
    "0 OR NULL": None, "COUNT(country)": 5, "COUNT(*)": 6, "NOT IN rows": 0,
}

BIGGEST_ORDER = """
    WITH ranked AS (
        SELECT customer_id, id AS order_id, amount,
               ROW_NUMBER() OVER (PARTITION BY customer_id
                                  ORDER BY amount DESC, order_date ASC) AS rn
        FROM orders
        WHERE amount IS NOT NULL
    )
    SELECT customer_id, order_id, amount FROM ranked WHERE rn = 1 ORDER BY customer_id
"""


def biggest_order_python(orders: list[tuple]) -> list[tuple]:
    """Pure-Python version of BIGGEST_ORDER on (id, customer_id, date, amount) tuples."""
    best: dict[int, tuple] = {}
    for oid, cid, day, amount in orders:
        if amount is None:
            continue
        key = (-amount, day)                     # bigger amount first, then earlier date
        if cid not in best or key < best[cid][0]:
            best[cid] = (key, oid, amount)
    return [(cid, oid, amount) for cid, (_, oid, amount) in sorted(best.items())]


def add_tickets(con: sqlite3.Connection) -> None:
    """Create and fill the tickets table of exercise 4."""
    con.execute("CREATE TABLE tickets (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id))")
    con.executemany("INSERT INTO tickets VALUES (?, ?)", [(1, 1), (2, 1), (3, 3)])


FANOUT_WRONG = """
    SELECT c.name, SUM(o.amount) AS spent, COUNT(t.id) AS n_tickets
    FROM customers c
    LEFT JOIN orders o ON o.customer_id = c.id
    LEFT JOIN tickets t ON t.customer_id = c.id
    GROUP BY c.name ORDER BY c.name
"""

FANOUT_FIXED = """
    WITH o AS (SELECT customer_id, SUM(amount) AS spent FROM orders GROUP BY customer_id),
         t AS (SELECT customer_id, COUNT(*) AS n_tickets FROM tickets GROUP BY customer_id)
    SELECT c.name, o.spent, COALESCE(t.n_tickets, 0) AS n_tickets
    FROM customers c
    LEFT JOIN o ON o.customer_id = c.id
    LEFT JOIN t ON t.customer_id = c.id
    ORDER BY c.name
"""

SPEND_PREV_30D = """
    SELECT id AS order_id,
           COALESCE(SUM(amount) OVER (
               PARTITION BY customer_id
               ORDER BY julianday(order_date)
               RANGE BETWEEN 30 PRECEDING AND 1 PRECEDING), 0) AS spend_prev_30d
    FROM orders
    ORDER BY id
"""


def spend_prev_30d_python(orders: list[tuple]) -> list[tuple[int, float]]:
    """Brute force: for each order, sum the same customer's amounts 1 to 30 days earlier."""
    out = []
    for oid, cid, day, _ in orders:
        d0 = date.fromisoformat(day)
        total = 0.0
        for _, cid2, day2, amount2 in orders:
            gap = (d0 - date.fromisoformat(day2)).days
            if cid2 == cid and 1 <= gap <= 30 and amount2 is not None:
                total += amount2
        out.append((oid, total))
    return sorted(out)
