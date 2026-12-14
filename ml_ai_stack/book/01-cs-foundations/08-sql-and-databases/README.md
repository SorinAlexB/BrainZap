# 1.8 SQL and relational databases

> Track: **Core** · Time: ~80 min · Prerequisites: [1.5 Discrete math, sets, and logic](../05-discrete-math-and-logic/README.md), [0.4 Python basics](../../00-start-here/04-python-basics/README.md)
>
> You will be able to: design a small schema with primary and foreign keys, write SELECT queries with filters, joins, grouping, subqueries and window functions, reason correctly about NULL, use an index, and pull query results into pandas without leaking future data into features.

**Origin.** Edgar F. Codd proposed the relational model at IBM in 1970 ([Codd 1970](#references)). Donald Chamberlin and Raymond Boyce designed SEQUEL, the language that became SQL, in 1974 ([Chamberlin and Boyce 1974](#references)); SQL was first standardized by ANSI in 1986. SQLite, the database built into Python, was started by D. Richard Hipp in 2000.

## Why this matters

Most of the world's training data starts life in a relational database: transactions, user events, medical records, logs. Before you can fit a model you have to get the right rows out, joined correctly, with features computed only from data that existed at prediction time. A wrong join silently duplicates rows and inflates a metric; a forgotten NULL rule drops customers; a feature computed over the whole table leaks the future into training. SQL is also how you interrogate data at scale: a query that runs in seconds on the database can take hours if you pull every row into Python first. It is the most widely used data language in industry, and data-science interviews almost always test it.

## Intuition

A relational database is a set of tables that point at each other. Our running example is a tiny shop:

```mermaid
erDiagram
    customers ||--o{ orders : places
    customers {
        INTEGER id PK
        TEXT name
        TEXT country
        TEXT signup_date
    }
    orders {
        INTEGER id PK
        INTEGER customer_id FK
        TEXT order_date
        REAL amount
    }
```

Each order row stores only the *id* of its customer, not the customer's name and country. If Ana changes country you update one row, not every order she ever placed. Questions are answered by combining tables on demand: "total spent per country" means *join* orders to customers on the customer id, *group* by country, *sum* the amounts.

SQL is **declarative**: you describe the result you want, and the database's *query planner* decides how to compute it (which index to use, which join algorithm, in what order). In Python you write the loop; in SQL you write the specification.

## The idea, precisely

### The relational model

- A **relation** (table) is a set of **tuples** (rows) that share the same **attributes** (columns), each with a type. Strictly, a relation is a set, so rows are unordered; SQL tables may contain duplicates unless a key forbids them, and have no row order unless you ask for one with ORDER BY.
- A **primary key** is a column (or set of columns) whose value is unique and non-NULL in every row: `customers.id`.
- A **foreign key** is a column whose values must appear as a key in another table: `orders.customer_id` refers to `customers.id`. It encodes a one-to-many relationship: one customer, many orders. A many-to-many relationship (orders and products) needs a third *junction* table with one row per pair, such as `order_items(order_id, product_id)`; it is what produces the fan-out described under Joins.
- **Normalization** means storing each fact once and linking with keys, as above. Analytics tables are often *denormalized* on purpose (one wide table, facts repeated) because reads are cheaper without joins.

### How a SELECT is evaluated

You write the clauses in this order:

```text
SELECT   columns and expressions
FROM     tables, joined
WHERE    row filter
GROUP BY grouping columns
HAVING   group filter
ORDER BY sort keys
LIMIT    number of rows
```

but they are evaluated, logically, in this order: FROM (and JOIN) → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT. That explains two classic errors: WHERE cannot use an aggregate like `SUM(amount)` (groups do not exist yet; use HAVING), and in standard SQL WHERE cannot use a column alias defined in SELECT (SELECT has not run yet; SQLite happens to allow it).

### Joins

For tables L and R and a condition such as `L.id = R.customer_id`:

- **INNER JOIN** returns one row for every pair (l, r) that satisfies the condition. A left row with no match disappears.
- **LEFT JOIN** returns the inner-join rows plus every unmatched left row once, with NULL in R's columns.
- A **one-to-many** join repeats each left row once per match. Joining two "many" sides on the same key multiplies: a customer with 3 orders and 2 support tickets yields 6 rows, and a SUM over them double-counts. This *join fan-out* is the most common silent SQL bug.

Databases implement joins with nested loops (O(|L|·|R|), or fast when the inner table has an index on the join key), **hash joins** (build a hash table on one side, probe it with the other: O(|L| + |R| + output)), or merge joins on sorted inputs. You will write a hash join below.

### NULL and three-valued logic

NULL means "unknown or missing". Any comparison with NULL, including `NULL = NULL`, is neither true nor false but **unknown**, and WHERE keeps only rows where the condition is *true*. The rules:

| Expression | Result |
| --- | --- |
| `NULL = 5`, `NULL = NULL`, `NULL <> 5` | NULL (unknown) |
| `x IS NULL`, `x IS NOT NULL` | true or false: the only correct NULL test |
| `TRUE AND NULL` / `FALSE AND NULL` | NULL / FALSE |
| `TRUE OR NULL` / `FALSE OR NULL` | TRUE / NULL |
| `NOT NULL` | NULL |
| `COUNT(*)` | counts rows |
| `COUNT(col)`, `SUM`, `AVG`, `MIN`, `MAX` | ignore NULLs |
| `5 NOT IN (1, NULL)` | NULL: the row is dropped |

The last row is a famous trap: `WHERE id NOT IN (SELECT customer_id FROM ...)` returns nothing if the subquery yields a single NULL. Use `NOT EXISTS` instead.

### Window functions

GROUP BY collapses each group to one row. A **window function** computes over a group (a *partition*) but keeps every row:

```text
SUM(amount) OVER (PARTITION BY customer_id ORDER BY order_date)    running total per customer
ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date)   1, 2, 3, ... within each customer
LAG(order_date) OVER (PARTITION BY customer_id ORDER BY order_date) previous row's value
```

These are the bread and butter of feature engineering: "amount of the previous order", "number of orders so far", "days since last order".

### Indexes

Without an index, `WHERE customer_id = 3` reads every row: a full **scan**, O(n). An **index** is a separate sorted structure (a B-tree in SQLite and most databases) mapping column values to rows, so the lookup is O(log n) plus the matching rows. Indexes speed up reads and joins on the indexed columns and slow down writes, which must update every index. Primary keys are indexed automatically.

### Transactions

A **transaction** groups statements so that they apply all together or not at all (`BEGIN ... COMMIT`, or `ROLLBACK` to undo). Databases promise ACID: Atomicity, Consistency, Isolation, Durability ([Kleppmann 2017, ch. 7](#references)). Python's `sqlite3` opens a transaction implicitly before data-changing statements; call `con.commit()` to keep the changes.

## Build it

The data and the pure-Python operations are in [`src/sql_scratch.py`](src/sql_scratch.py). We create the database in memory, so nothing touches disk.

### Step 1: create the database and run a first query

```python
import sqlite3
from sql_scratch import make_shop_db, CUSTOMERS, ORDERS

con = make_shop_db()


def show(sql, params=()):
    """Run a query and print the result as a small aligned table."""
    cur = con.execute(sql, params)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    cells = [cols] + [["NULL" if v is None else str(v) for v in r] for r in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(cols))]
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip())


print("SQLite version:", sqlite3.sqlite_version.split(".")[0] + ".x")
show("SELECT * FROM customers")
```

Expected output:

```text
SQLite version: 3.x
id  name  country  signup_date
1   Ana   PT       2024-01-05
2   Ben   UK       2024-01-20
3   Chen  CN       2024-02-11
4   Dara  UK       2024-03-02
5   Eli   NULL     2024-03-15
6   Fay   PT       2024-04-01
```

### Step 2: filter, sort, limit

```python
show("""
    SELECT id, customer_id, order_date, amount
    FROM orders
    WHERE amount >= 40 AND order_date < '2024-04-01'
    ORDER BY amount DESC
    LIMIT 3
""")
```

Expected output:

```text
id   customer_id  order_date  amount
108  3            2024-03-22  95.0
104  3            2024-02-20  80.0
106  4            2024-03-05  60.0
```

Dates are stored as ISO-8601 text (`YYYY-MM-DD`), which sorts and compares correctly as strings. SQLite has no separate date type; its date functions work on such strings.

### Step 3: NULL in action

```python
show("""
    SELECT COUNT(*) AS n_rows, COUNT(amount) AS n_amounts,
           SUM(amount) AS total, ROUND(AVG(amount), 2) AS avg_amount
    FROM orders
""")
print()
show("SELECT name FROM customers WHERE country = NULL")        # never true
show("SELECT name FROM customers WHERE country IS NULL")
show("SELECT name FROM customers WHERE country <> 'UK'")       # Eli is missing
```

Expected output:

```text
n_rows  n_amounts  total  avg_amount
12      11         469.0  42.64

name
name
Eli
name
Ana
Chen
Fay
```

`AVG` divided by 11, not 12: it skipped the NULL amount. `country = NULL` matched nobody, not even Eli. And `country <> 'UK'` silently dropped Eli as well, because "unknown is not UK" is unknown, not true. If Eli should count as "not UK", write `country IS NOT 'UK'` (SQLite) or `country IS DISTINCT FROM 'UK'` (standard SQL), or `COALESCE(country, '?') <> 'UK'`.

### Step 4: joins and fan-out

```python
show("""
    SELECT c.name, COUNT(o.id) AS n_orders, SUM(o.amount) AS spent
    FROM customers AS c
    LEFT JOIN orders AS o ON o.customer_id = c.id
    GROUP BY c.id, c.name
    ORDER BY spent DESC
""")
```

Expected output:

```text
name  n_orders  spent
Chen  3         190.0
Ana   4         149.0
Dara  2         60.0
Eli   1         40.0
Ben   2         30.0
Fay   0         NULL
```

With an INNER JOIN, Fay (no orders) would vanish from the result. `COUNT(o.id)` counts her as 0 because the LEFT JOIN filled `o.id` with NULL; `COUNT(*)` would have said 1. SQLite sorts NULL as smaller than any value, so she comes last in descending order.

Now the fan-out bug. Join orders to themselves on the customer id, as you might do by mistake when attaching "all of a customer's orders" twice:

```python
show("""
    SELECT SUM(a.amount) AS inflated_total
    FROM orders AS a JOIN orders AS b ON a.customer_id = b.customer_id
""")
```

Expected output:

```text
inflated_total
1386.0
```

The true total is 469.0. Each of Ana's 4 orders appears 4 times (4 × 149.0 = 596.0), each of Chen's 3 orders 3 times, and so on. When a total looks too large, count rows before and after each join.

### Step 5: grouping, HAVING, subqueries and CTEs

```python
show("""
    WITH per_customer AS (
        SELECT customer_id, SUM(amount) AS spent, COUNT(*) AS n
        FROM orders
        GROUP BY customer_id
    )
    SELECT c.country, COUNT(*) AS customers, SUM(p.spent) AS spent
    FROM per_customer AS p JOIN customers AS c ON c.id = p.customer_id
    GROUP BY c.country
    HAVING SUM(p.spent) > 50
    ORDER BY spent DESC
""")
print()
show("""
    SELECT name FROM customers AS c
    WHERE NOT EXISTS (SELECT 1 FROM orders AS o WHERE o.customer_id = c.id)
""")
```

Expected output:

```text
country  customers  spent
CN       1          190.0
PT       1          149.0
UK       2          90.0

name
Fay
```

`WITH ... AS (...)` names a subquery, a **common table expression**, so a long query reads top to bottom. HAVING filters groups after aggregation; the NULL-country group (Eli, 40.0) fails the test and is dropped. PT shows one customer because Fay never ordered, so she is not in `per_customer`.

### Step 5b: CASE, DISTINCT and UNION

`CASE WHEN` is SQL's if/else: it returns the value of the first branch whose condition is true. Inside an aggregate it counts or sums only the rows that meet a condition, which is the everyday way to build features and labels in SQL (*conditional aggregation*).

```python
show("""
    SELECT id, amount,
           CASE WHEN amount IS NULL THEN 'missing'
                WHEN amount >= 50 THEN 'big'
                ELSE 'small' END AS size
    FROM orders
    WHERE customer_id IN (3, 4)
    ORDER BY id
""")
print()
show("""
    SELECT customer_id,
           SUM(CASE WHEN amount >= 50 THEN 1 ELSE 0 END) AS big_orders,
           COUNT(*) AS n_orders
    FROM orders
    GROUP BY customer_id
    ORDER BY customer_id
""")
```

Expected output:

```text
id   amount  size
104  80.0    big
106  60.0    big
108  95.0    big
110  NULL    missing
111  15.0    small

customer_id  big_orders  n_orders
1            1           4
2            0           2
3            2           3
4            1           2
5            0           1
```

Without the `IS NULL` branch, order 110 would fall into `ELSE 'small'`, because `NULL >= 50` is unknown, not true. `SELECT DISTINCT` removes duplicate rows from the result, and `UNION` stacks two queries with the same columns and also removes duplicates; `UNION ALL` keeps them (and is faster, because it skips the de-duplication):

```python
show("SELECT DISTINCT country FROM customers ORDER BY country")
print()
show("""SELECT country FROM customers WHERE id <= 2
        UNION
        SELECT country FROM customers WHERE id = 4 ORDER BY country""")
print()
show("""SELECT country FROM customers WHERE id <= 2
        UNION ALL
        SELECT country FROM customers WHERE id = 4 ORDER BY country""")
```

Expected output:

```text
country
NULL
CN
PT
UK

country
PT
UK

country
PT
UK
UK
```

`DISTINCT` treats NULLs as equal to each other (one NULL row survives), unlike `=`. Customers 1 and 2 are in PT and UK and customer 4 is in UK, so `UNION` returns each country once and `UNION ALL` returns UK twice.

### Step 6: window functions for features

For each order: the customer's order number, the running total, and the days since that customer's previous order.

```python
show("""
    SELECT customer_id AS cust, id AS order_id, order_date, amount,
           ROW_NUMBER() OVER w AS nth,
           SUM(amount) OVER w AS running_total,
           julianday(order_date) - julianday(LAG(order_date) OVER w) AS days_since_prev
    FROM orders
    WHERE customer_id IN (1, 3)
    WINDOW w AS (PARTITION BY customer_id ORDER BY order_date)
    ORDER BY customer_id, order_date
""")
```

Expected output:

```text
cust  order_id  order_date  amount  nth  running_total  days_since_prev
1     101       2024-01-10  30.0    1    30.0           NULL
1     102       2024-02-03  45.5    2    75.5           24.0
1     105       2024-03-01  22.5    3    98.0           27.0
1     112       2024-04-18  51.0    4    149.0          48.0
3     104       2024-02-20  80.0    1    80.0           NULL
3     108       2024-03-22  95.0    2    175.0          31.0
3     111       2024-04-10  15.0    3    190.0          19.0
```

Every row survives, unlike GROUP BY. Each feature on a row uses that row and the rows of the same customer with the same or an earlier date (ties on the same date are all included, as the quiz explains). That is what a model predicting from that order's point in time is allowed to see, with one caveat: if you predict something about this order itself, such as its amount, exclude the current row with a frame like `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`.

### Step 7: indexes and the query plan

```python
def plan(sql):
    for row in con.execute("EXPLAIN QUERY PLAN " + sql):
        print(row[-1])


query = "SELECT * FROM orders WHERE customer_id = 3"
plan(query)
con.execute("CREATE INDEX idx_orders_customer ON orders(customer_id)")
plan(query)
```

Expected output:

```text
SCAN orders
SEARCH orders USING INDEX idx_orders_customer (customer_id=?)
```

Before the index SQLite must scan all rows; after, it searches the B-tree. With 12 rows it makes no difference, with 100 million it is the difference between milliseconds and minutes.

### Step 8: the same operations in pure Python

A WHERE is a filter, a join is a dictionary lookup (a hash join), a GROUP BY is a dict of lists. Our versions in `src/sql_scratch.py` follow SQL's NULL rules; check them against SQLite:

```python
from sql_scratch import as_rows, where, select, inner_join, left_join, group_by

customers = as_rows(["id", "name", "country", "signup_date"], CUSTOMERS)
orders = as_rows(["id", "customer_id", "order_date", "amount"], ORDERS)

joined = left_join(customers, orders, "id", "customer_id", right_prefix="o_")
ours = group_by(joined, "name", {"n_orders": ("count", "o_id"), "spent": ("sum", "o_amount")})
sql = con.execute("""
    SELECT c.name, COUNT(o.id), SUM(o.amount)
    FROM customers c LEFT JOIN orders o ON o.customer_id = c.id
    GROUP BY c.name ORDER BY c.name
""").fetchall()
assert [(r["name"], r["n_orders"], r["spent"]) for r in ours] == sql
print(ours[0], ours[-1])

big = select(where(orders, lambda r: r["amount"] is not None and r["amount"] >= 60), ["id", "amount"])
assert big == as_rows(["id", "amount"], con.execute("SELECT id, amount FROM orders WHERE amount >= 60"))
print(big)
assert len(inner_join(orders, orders, "customer_id", "customer_id")) == \
       con.execute("SELECT COUNT(*) FROM orders a JOIN orders b ON a.customer_id = b.customer_id").fetchone()[0]
```

Expected output:

```text
{'name': 'Ana', 'n_orders': 4, 'spent': 149.0} {'name': 'Fay', 'n_orders': 0, 'spent': None}
[{'id': 104, 'amount': 80.0}, {'id': 106, 'amount': 60.0}, {'id': 108, 'amount': 95.0}]
```

Our `big` came out in id order and matched SQLite's here, but only by luck: without ORDER BY, SQL promises no order at all. Real code should sort before comparing.

## Use it

### Parameters, never string formatting

Pass values as parameters with `?` placeholders. Formatting them into the SQL string lets a malicious or merely unlucky value rewrite the query (**SQL injection**):

```python
name = "x' OR '1'='1"
unsafe = f"SELECT COUNT(*) FROM customers WHERE name = '{name}'"
print("formatted string:", con.execute(unsafe).fetchone()[0], "rows")
print("parameter       :", con.execute("SELECT COUNT(*) FROM customers WHERE name = ?", (name,)).fetchone()[0], "rows")
```

Expected output:

```text
formatted string: 6 rows
parameter       : 0 rows
```

### Transactions

```python
try:
    with con:                                  # commits on success, rolls back on an exception
        con.execute("UPDATE orders SET amount = amount * 2")
        raise RuntimeError("something failed halfway")
except RuntimeError:
    pass
print("total after rollback:", con.execute("SELECT SUM(amount) FROM orders").fetchone()[0])
```

Expected output:

```text
total after rollback: 469.0
```

### pandas and DuckDB

`pandas.read_sql_query` runs a query and returns a DataFrame. Do the heavy filtering and aggregation in SQL and pull back only what you need.

```python
import pandas as pd

df = pd.read_sql_query("SELECT * FROM orders", con, parse_dates=["order_date"])
by_customer = df.groupby("customer_id")["amount"].agg(["count", "sum"])
print(by_customer)
```

Expected output:

```text
             count    sum
customer_id
1                4  149.0
2                2   30.0
3                3  190.0
4                1   60.0
5                1   40.0
```

pandas' `count` also skips missing values (customer 4 has 2 orders, one with a NULL amount), matching SQL's `COUNT(amount)`.

[DuckDB](https://duckdb.org/) is an in-process analytical database: like SQLite it needs no server, but it stores data by column and runs queries in parallel, so it is much faster for aggregations over millions of rows. It can query a pandas DataFrame, a Parquet file or a CSV file directly by name. ([5.8 Big data tools](../../05-data-science/08-big-data-tools/README.md) goes further.)

```python
import duckdb

customers_df = pd.read_sql_query("SELECT * FROM customers", con)
orders_df = df
result = duckdb.sql("""
    SELECT c.country, SUM(o.amount) AS spent
    FROM orders_df AS o JOIN customers_df AS c ON c.id = o.customer_id
    GROUP BY c.country
    ORDER BY spent DESC NULLS LAST
""").df()
print(result)
```

Expected output:

```text
  country  spent
0      CN  190.0
1      PT  149.0
2      UK   90.0
3     NaN   40.0
```

### Point-in-time features: no peeking

Suppose we predict, on 2024-03-10, which customers will order again within a month. Features may use only orders strictly before the cutoff; the label uses only orders on or after it. Put the cutoff in the query so leakage is impossible by construction:

```python
features = pd.read_sql_query("""
    SELECT c.id AS customer_id,
           COUNT(o.id)                       AS n_orders_before,
           COALESCE(SUM(o.amount), 0)        AS spent_before,
           julianday(:cutoff) - julianday(MAX(o.order_date)) AS days_since_last
    FROM customers c
    LEFT JOIN orders o ON o.customer_id = c.id AND o.order_date < :cutoff
    WHERE c.signup_date < :cutoff
    GROUP BY c.id
    ORDER BY c.id
""", con, params={"cutoff": "2024-03-10"})
labels = pd.read_sql_query("""
    SELECT DISTINCT customer_id, 1 AS orders_next_month FROM orders
    WHERE order_date >= :cutoff AND order_date < :horizon
""", con, params={"cutoff": "2024-03-10", "horizon": "2024-04-10"})
table = features.merge(labels, on="customer_id", how="left").fillna({"orders_next_month": 0})
table["orders_next_month"] = table["orders_next_month"].astype(int)
print(table.to_string())
```

Expected output:

```text
   customer_id  n_orders_before  spent_before  days_since_last  orders_next_month
0            1                3          98.0              9.0                  0
1            2                2          30.0              1.0                  0
2            3                1          80.0             19.0                  1
3            4                1          60.0              5.0                  1
```

The date condition sits in the `ON` clause, not in `WHERE`, so a customer with no earlier orders would still appear (with zero counts) instead of being dropped. Eli and Fay signed up after the cutoff, so they are not in the training table at all: on 2024-03-10 they were not customers yet. Ana's order on 2024-04-18 falls after the horizon, so her label is 0.

## Common mistakes

- **Comparing with NULL using `=` or `<>`.** `x = NULL` is never true, and `x <> 'UK'` silently drops rows where x is NULL. Use `IS NULL`, `IS NOT NULL`, or handle NULL explicitly with `COALESCE`.
- **Join fan-out.** Joining two one-to-many relationships multiplies rows and inflates sums and counts. Aggregate each side first (in a CTE), then join, and compare row counts.
- **Filtering the right table of a LEFT JOIN in WHERE.** `LEFT JOIN orders o ON ... WHERE o.amount > 10` turns it back into an inner join, because unmatched rows have NULL amounts. Put such conditions in the `ON` clause if unmatched rows should stay.
- **`NOT IN` with a subquery that can return NULL.** It returns no rows at all. Use `NOT EXISTS`.
- **Building SQL with f-strings.** Use parameters (`?` or `:name`), always, even for "trusted" values.

## Summary

- A relational database stores facts once in tables linked by primary and foreign keys; SQL describes the result, and the planner chooses how to compute it.
- Logical evaluation order: FROM/JOIN → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT. Without ORDER BY, row order is undefined.
- INNER JOIN keeps matching pairs; LEFT JOIN also keeps unmatched left rows with NULLs; one-to-many joins repeat rows, and two of them multiply.
- NULL is unknown: comparisons with it are unknown, WHERE keeps only true, aggregates except COUNT(*) skip NULLs, and NOT IN with a NULL returns nothing.
- Window functions (`OVER (PARTITION BY ... ORDER BY ...)`) compute running and lagged features while keeping every row; indexes turn scans into B-tree searches; parameters prevent SQL injection; cutoff dates in the query prevent feature leakage.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Codd, E. F. (1970). A relational model of data for large shared data banks. *Communications of the ACM*, 13(6), 377–387. https://doi.org/10.1145/362384.362685
- Chamberlin, D. D., Boyce, R. F. (1974). SEQUEL: A structured English query language. *Proceedings of the 1974 ACM SIGFIDET Workshop on Data Description, Access and Control*, 249–264. https://doi.org/10.1145/800296.811515
- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapters 2 (data models and query languages), 3 (storage and retrieval: B-trees and indexes), 7 (transactions).
- SQLite documentation: SELECT, window functions, NULL handling, EXPLAIN QUERY PLAN. https://www.sqlite.org/lang_select.html, https://www.sqlite.org/windowfunctions.html, https://www.sqlite.org/nulls.html, https://www.sqlite.org/eqp.html
- Python Software Foundation. `sqlite3` — DB-API 2.0 interface for SQLite databases. https://docs.python.org/3/library/sqlite3.html
- Raasveldt, M., Mühleisen, H. (2019). DuckDB: an embeddable analytical database. *Proceedings of SIGMOD 2019*, 1981–1984. https://doi.org/10.1145/3299869.3320212
