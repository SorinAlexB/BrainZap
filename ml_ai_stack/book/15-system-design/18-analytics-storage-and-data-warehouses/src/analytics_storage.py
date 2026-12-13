"""Analytics storage, chapter 15.18: an OLTP database, an ETL job into a star schema, a snowflake variant,
sorted column segments, a buffered column-store write path and a data cube. Seeded and synthetic."""
from __future__ import annotations

import datetime as dt
import sqlite3

import duckdb
import numpy as np
import pandas as pd

HOLIDAYS = {(1, 1), (7, 4), (11, 28), (12, 25)}         # month, day: a tiny illustrative holiday calendar
CATEGORIES = ["fruit", "dairy", "bakery", "drinks", "snacks"]
REGIONS = ["north", "south", "east", "west"]
YEAR = 2024


def is_holiday(d: dt.date) -> bool:
    return (d.month, d.day) in HOLIDAYS


# ------------------------------------------------------------------ the OLTP side

def make_oltp(seed: int = 0, n_customers: int = 200, n_products: int = 40, n_orders: int = 6000) -> sqlite3.Connection:
    """Three normalised tables in SQLite. A few orders are dirty (zero quantity or missing price), as real
    operational data is: ETL has to deal with them."""
    rng = np.random.default_rng(seed)
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, region TEXT);
        CREATE TABLE products  (id INTEGER PRIMARY KEY, name TEXT, category TEXT);
        CREATE TABLE orders    (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id),
                                product_id INTEGER REFERENCES products(id), store TEXT, ordered_on TEXT,
                                qty INTEGER, price REAL);""")
    db.executemany("INSERT INTO customers VALUES (?,?,?)",
                   [(i, f"cust{i}", REGIONS[int(rng.integers(0, 4))]) for i in range(n_customers)])
    db.executemany("INSERT INTO products VALUES (?,?,?)",
                   [(i, f"item{i}", CATEGORIES[i % len(CATEGORIES)]) for i in range(n_products)])
    start = dt.date(YEAR, 1, 1)
    rows = []
    for i in range(n_orders):
        day = start + dt.timedelta(days=int(rng.integers(0, 366)))
        qty = int(rng.integers(1, 6))
        price = round(float(rng.uniform(1, 20)), 2)
        if i % 97 == 0:
            qty = 0                                    # dirty: cancelled line
        if i % 131 == 0:
            price = None                               # dirty: price missing
        rows.append((i, int(rng.integers(0, n_customers)), int(rng.integers(0, n_products)),
                     f"store{int(rng.integers(0, 6))}", day.isoformat(), qty, price))
    db.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?)", rows)
    db.commit()
    return db


def etl(oltp: sqlite3.Connection) -> duckdb.DuckDBPyConnection:
    """Extract from the OLTP database, clean (drop zero-quantity and priceless lines), transform
    (surrogate keys, a date dimension with flags, net_price = qty * price) and load a star schema into DuckDB."""
    orders = pd.read_sql("SELECT * FROM orders", oltp)
    customers = pd.read_sql("SELECT * FROM customers", oltp)
    products = pd.read_sql("SELECT * FROM products", oltp)
    orders = orders[(orders.qty > 0) & orders.price.notna()].copy()
    orders["d"] = pd.to_datetime(orders.ordered_on).dt.date

    days = [dt.date(YEAR, 1, 1) + dt.timedelta(days=i) for i in range(366)]
    dim_date = pd.DataFrame({"date_key": [d.year * 10000 + d.month * 100 + d.day for d in days], "date": days,
                             "weekday": [d.strftime("%a") for d in days], "month": [d.month for d in days],
                             "is_weekend": [d.weekday() >= 5 for d in days], "is_holiday": [is_holiday(d) for d in days]})
    stores = sorted(orders.store.unique())
    dim_store = pd.DataFrame({"store_key": range(len(stores)), "store": stores,
                              "region": [REGIONS[i % 4] for i in range(len(stores))]})
    dim_product = products.rename(columns={"id": "product_key"})
    dim_customer = customers.rename(columns={"id": "customer_key"})
    fact = pd.DataFrame({
        "date_key": orders.d.map(lambda d: d.year * 10000 + d.month * 100 + d.day),
        "product_key": orders.product_id, "store_key": orders.store.map(dict(zip(stores, dim_store.store_key))),
        "customer_key": orders.customer_id, "qty": orders.qty, "net_price": (orders.qty * orders.price).round(2)}).reset_index(drop=True)
    con = duckdb.connect(":memory:")
    for name, df in [("dim_date", dim_date), ("dim_store", dim_store), ("dim_product", dim_product),
                     ("dim_customer", dim_customer), ("fact_sales", fact)]:
        con.register(f"_{name}", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM _{name}")
        con.unregister(f"_{name}")
    return con


def snowflake_product(con: duckdb.DuckDBPyConnection) -> None:
    """Normalise the product dimension: category moves to its own table (a snowflake)."""
    con.execute("CREATE TABLE dim_category AS SELECT row_number() OVER (ORDER BY category) AS category_key, category "
                "FROM (SELECT DISTINCT category FROM dim_product)")
    con.execute("CREATE TABLE dim_product_sf AS SELECT p.product_key, p.name, c.category_key "
                "FROM dim_product p JOIN dim_category c USING (category)")


def units_by_category_weekday(con: duckdb.DuckDBPyConnection, snowflake: bool = False, holidays_only: bool = True) -> list[tuple]:
    where = "WHERE d.is_holiday" if holidays_only else ""
    if snowflake:
        sql = f"""SELECT c.category, d.weekday, SUM(f.qty) AS units FROM fact_sales f
                  JOIN dim_date d USING (date_key) JOIN dim_product_sf p USING (product_key)
                  JOIN dim_category c USING (category_key) {where} GROUP BY 1, 2 ORDER BY 1, 2"""
    else:
        sql = f"""SELECT p.category, d.weekday, SUM(f.qty) AS units FROM fact_sales f
                  JOIN dim_date d USING (date_key) JOIN dim_product p USING (product_key)
                  {where} GROUP BY 1, 2 ORDER BY 1, 2"""
    return [(a, b, int(c)) for a, b, c in con.execute(sql).fetchall()]


def oracle_units(oltp: sqlite3.Connection, holidays_only: bool = True) -> list[tuple]:
    """The same answer straight from the OLTP tables with pandas, as an independent check."""
    df = pd.read_sql("SELECT o.ordered_on, o.qty, o.price, p.category FROM orders o JOIN products p ON p.id = o.product_id", oltp)
    df = df[(df.qty > 0) & df.price.notna()].copy()
    df["d"] = pd.to_datetime(df.ordered_on).dt.date
    if holidays_only:
        df = df[df.d.map(is_holiday)]
    df["weekday"] = df.d.map(lambda d: d.strftime("%a"))
    g = df.groupby(["category", "weekday"]).qty.sum().reset_index().sort_values(["category", "weekday"])
    return [(r.category, r.weekday, int(r.qty)) for r in g.itertuples()]


# ----------------------------------------------------- sort order and run-length encoding

def rle_runs(col: np.ndarray) -> int:
    """Number of runs of equal consecutive values."""
    col = np.asarray(col)
    return 0 if len(col) == 0 else int(1 + np.count_nonzero(col[1:] != col[:-1]))


def sort_columns(columns: dict[str, np.ndarray], keys: list[str]) -> dict[str, np.ndarray]:
    """Sort the table by `keys` (first key most significant). One permutation is applied to every column, so
    row i of the result is still one original row."""
    order = np.lexsort([columns[k] for k in reversed(keys)])
    return {name: col[order] for name, col in columns.items()}


def row_at(columns: dict[str, np.ndarray], i: int) -> tuple:
    return tuple(col[i].item() for col in columns.values())


# ------------------------------------------------------------------ a column-store write path

class ColumnStore:
    """Sorted immutable column segments plus an in-memory row buffer. A flush sorts the buffer and writes it
    as a new segment (the LSM-tree idea). Queries read the segments and the buffer."""

    def __init__(self, names: list[str], sort_key: str, width: int = 8):
        self.names, self.sort_key, self.width = names, sort_key, width
        self.segments: list[dict[str, np.ndarray]] = []
        self.buffer: list[tuple] = []
        self.bytes_written = 0

    def insert(self, row: tuple) -> None:
        self.buffer.append(row)

    def flush(self) -> None:
        if not self.buffer:
            return
        arr = np.array(self.buffer)
        cols = {n: arr[:, i] for i, n in enumerate(self.names)}
        self.segments.append(sort_columns(cols, [self.sort_key]))
        self.bytes_written += arr.size * self.width
        self.buffer = []

    def compact(self) -> None:
        """Merge all segments into one sorted segment (bytes rewritten are counted)."""
        if len(self.segments) <= 1:
            return
        merged = {n: np.concatenate([s[n] for s in self.segments]) for n in self.names}
        self.segments = [sort_columns(merged, [self.sort_key])]
        self.bytes_written += len(merged[self.names[0]]) * len(self.names) * self.width

    def n_rows(self) -> int:
        return sum(len(s[self.names[0]]) for s in self.segments) + len(self.buffer)

    def sum_where(self, column: str, between: tuple[float, float], key: str | None = None) -> float:
        """SUM(column) WHERE key BETWEEN lo AND hi, over segments and buffer."""
        key = key or self.sort_key
        lo, hi = between
        total = 0.0
        for s in self.segments:
            mask = (s[key] >= lo) & (s[key] <= hi)
            total += float(s[column][mask].sum())
        ki, ci = self.names.index(key), self.names.index(column)
        total += sum(r[ci] for r in self.buffer if lo <= r[ki] <= hi)
        return total


def bytes_in_place_insert(n_rows: int, n_cols: int, width: int, position: int) -> int:
    """Inserting one row at `position` of sorted, compressed-by-position columns shifts every later value in every column."""
    return (n_rows - position) * n_cols * width


# --------------------------------------------------------- data cubes and materialised views

def build_cube(date_idx: np.ndarray, product_idx: np.ndarray, amount: np.ndarray, n_dates: int, n_products: int) -> np.ndarray:
    """A two-dimensional data cube: SUM(amount) for every (date, product) cell."""
    cube = np.zeros((n_dates, n_products))
    np.add.at(cube, (date_idx, product_idx), amount)
    return cube


def cube_insert(cube: np.ndarray, d: int, p: int, amount: float) -> None:
    """Incremental maintenance: one new fact touches exactly one cell. (A cube with roll-ups stored too would touch one cell per level.)"""
    cube[d, p] += amount


def cube_can_answer(cube_dims: set[str], needs: set[str]) -> bool:
    """A pre-aggregated cube answers a query only if every dimension the query groups or filters by is a cube dimension."""
    return needs <= cube_dims
