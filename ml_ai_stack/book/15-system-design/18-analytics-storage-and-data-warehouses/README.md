# 15.18 Data warehouses, star schemas and data cubes

> Track: **Deep** · Time: ~75 min · Prerequisites: [15.2 Data models and query languages](../02-data-models-and-query-languages/README.md), [15.3 Storage engines](../03-storage-engines/README.md), [1.8 SQL and databases](../../01-cs-foundations/08-sql-and-databases/README.md)
>
> You will be able to: contrast transaction processing with analytics, load a star schema from an operational database with a small ETL job and check the result against an independent computation, turn a star into a snowflake and say what it costs, show how sort order drives column compression, build a column store that accepts writes through a buffer and sorted segments, and use a data cube as a materialised view while naming what it cannot answer.

This chapter accompanies the analytics sections of chapter 3 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "Storage and Retrieval": transaction processing versus analytics, data warehousing, stars and snowflakes, sort order in column storage, writing to column storage, and aggregation with data cubes and materialised views. It can be read right after [15.3](../03-storage-engines/README.md), which introduces column layouts and run-length encoding. Text is paraphrased; the schemas, the data (synthetic and seeded) and the code are our own.

**Origin.** Codd, Codd and Salley named "online analytical processing" (OLAP) in 1993 to distinguish multi-dimensional analysis from transaction processing ([Codd et al. 1993](#references)). Kimball's dimensional-modelling method (fact tables with dimension tables, the star schema) became the standard way to organise a warehouse ([Kimball and Ross 2013](#references)). The data cube operator, GROUP BY CUBE and ROLLUP, was proposed by Gray and colleagues in 1997 ([Gray et al. 1997](#references)). Column stores with sorted, compressed projections were described in the C-Store paper in 2005 ([Stonebraker et al. 2005](#references)), and the combination of an in-memory write store with immutable column files follows the log-structured merge idea ([O'Neil et al. 1996](#references)).

## Why this matters

The data an ML team trains on usually does not come from the application's database directly. It comes from a warehouse or lake that was built from it. If you do not know how that copy is made you cannot say why a label count differs from the production count, why a feature built "as of yesterday" is not what the live system saw, or why a query that takes milliseconds on the application database takes minutes there, and the other way round. The same model also explains where a feature store gets its offline half, why analysts ask for a date dimension, and why a pre-aggregated dashboard answers some questions instantly and cannot answer the next one at all.

## Intuition

A shop's till system records each sale as it happens: look up a product, write one row, never read more than a few rows. A manager asks "how many units of each category did we sell on public holidays, by weekday, across a year?". That touches millions of rows but only three of their columns, and it should not slow the tills down. So the data is copied, nightly or continuously, into a second system shaped for that kind of question: sale events in the middle (what happened, how much), the things they refer to around them (when, what, where, who). That shape is a star.

```mermaid
flowchart LR
    subgraph OLTP[operational databases]
      A[orders] --- B[customers]
      A --- C[products]
    end
    OLTP -->|extract, clean, transform, load| F
    subgraph Warehouse
      F[fact_sales] --- D1[dim_date]
      F --- D2[dim_product]
      F --- D3[dim_store]
      F --- D4[dim_customer]
    end
```

## The idea, precisely

### Transaction processing versus analytics

| | Transaction processing (OLTP) | Analytics (OLAP) |
|---|---|---|
| Typical read | A few rows, by key | Aggregates over very many rows, a few columns |
| Typical write | Random small inserts and updates from users | Bulk load (ETL) or a stream of events |
| Used by | End users through an application | Analysts, dashboards, ML pipelines |
| Data | The latest state | The history of events |
| Size | Gigabytes to terabytes | Terabytes to petabytes |
| Bottleneck | Disk seeks, lock contention | Disk or network bandwidth |

These differ so much that a database tuned for one does badly at the other. Running heavy analytical queries on the production database slows the application, so organisations keep a separate **data warehouse**: a read-only copy, loaded from the operational systems, where analysts can run expensive queries freely. Data gets in by **ETL** (extract from the sources, transform into the analytic shape and clean, load), either periodically or from a stream of changes ([15.10](../10-stream-processing/README.md)). **ELT** loads raw data first and transforms inside the warehouse, which suits warehouses that are cheap to compute in. A **data lake** keeps the raw files in any format and applies a schema when reading, as discussed with schema-on-read in [15.9](../09-batch-processing/README.md). The warehouse often speaks SQL like the operational database, but its internals (column storage, bulk loading, scans spread over many machines) are different.

### Fact tables, dimension tables, stars and snowflakes

The usual analytic shape is a **fact table** with one row per event (a sale, a click, a prediction request) holding the measures (quantity, net price) and foreign keys to **dimension tables** that describe the who, what, where and when of the event: product, store, customer, and a date dimension with one row per day, carrying the weekday, the month and a holiday flag so that "sales on holidays" is a simple join and not date arithmetic in every query. Drawn as a picture, with the fact in the middle and the dimensions radiating out, it looks like a star: the **star schema**. In a **snowflake schema** the dimensions are further normalised into sub-dimensions (product to category to department). Snowflakes avoid repeating category names, but need more joins and are harder for analysts to explore, so stars are more common. Fact tables are often very wide (hundreds of columns) and queries touch few of them.

### Why warehouses store columns, and how sort order matters

A row-oriented store reads whole rows from disk to answer a query on three columns. A column-oriented store keeps each column's values together, so a query reads only the columns it needs ([15.3](../03-storage-engines/README.md)), and a column of few distinct values compresses well with bitmaps and run-length encoding. For this, the order of rows matters: rows must be sorted as **whole rows**, because the *i*-th value in every column file belongs to the same row, and you cannot sort each column independently without losing the connection between them. The administrator chooses the **sort key** from the common queries (often the date first, so range filters on dates read a small contiguous part); the first sort column ends up with long runs and compresses best, the second only within each value of the first, and so on. Since the data is replicated anyway, replicas can use *different sort orders* and a query is sent to the replica whose order suits it; that is the column-store counterpart of a secondary index.

### Writing to column storage

An insert into the middle of a sorted, compressed column file would rewrite every column file after that position. So a column store never updates in place: writes go to an in-memory, row-oriented structure, and when it is large enough it is sorted and written out as new column segments, merged in the background. A query reads both the segments and the in-memory part and combines them. This is the log-structured idea of [15.3](../03-storage-engines/README.md) applied to columns.

### Aggregation: materialised views and data cubes

Many queries compute the same aggregates (sums, counts) again and again, so it is tempting to cache them. A **materialised view** is a copy of a query's result written to disk; unlike a virtual view it must be updated when the data changes, which is why operational databases rarely use them (every write would update the view) but warehouses, with bulk loads, can. A **data cube** (OLAP cube) is a grid of aggregates, one cell per combination of dimension values (say per date and per product), with totals along each axis available by summing. Reading a total over all dates for a product is then one lookup of a precomputed row or column. The cost is flexibility: the cube can only answer questions along the dimensions it was built for. A filter on store region, which the cube does not contain, needs the raw facts. So warehouses keep the raw data and use cubes only for the queries that are known to be frequent.

## Build it

Everything below is synthetic and seeded. Code is in [`src/analytics_storage.py`](src/analytics_storage.py).

### Step 1: an operational database, an ETL job and a star

`make_oltp` builds three normalised SQLite tables (customers, products, orders) with some dirty rows: cancelled lines with quantity zero and lines with a missing price. `etl` cleans them and loads a star schema into DuckDB with a date dimension that carries weekday and holiday flags. We run a typical analytic query and check it against pandas computed straight from the operational tables, which shares no code with the SQL.

```python
from analytics_storage import etl, make_oltp, oracle_units, units_by_category_weekday

oltp = make_oltp(seed=0)
orders_in = oltp.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
con = etl(oltp)
facts = con.execute("SELECT COUNT(*) FROM fact_sales").fetchone()[0]
print(f"orders in the OLTP database: {orders_in}; fact rows after cleaning: {facts} ({orders_in - facts} dirty rows dropped)")
print("tables:", [r[0] for r in con.execute("SHOW TABLES").fetchall()])
print("holiday days in dim_date:", con.execute("SELECT COUNT(*) FROM dim_date WHERE is_holiday").fetchone()[0])

star = units_by_category_weekday(con, holidays_only=True)
print("units per category and weekday on holidays (first 6 of", len(star), "rows):", star[:6])
print("equals pandas on the OLTP tables:", star == oracle_units(oltp, holidays_only=True))
```

```text
orders in the OLTP database: 6000; fact rows after cleaning: 5893 (107 dirty rows dropped)
tables: ['dim_customer', 'dim_date', 'dim_product', 'dim_store', 'fact_sales']
holiday days in dim_date: 4
units per category and weekday on holidays (first 6 of 15 rows): [('bakery', 'Mon', 10), ('bakery', 'Thu', 23), ('bakery', 'Wed', 6), ('dairy', 'Mon', 15), ('dairy', 'Thu', 11), ('dairy', 'Wed', 8)]
equals pandas on the OLTP tables: True
```

The query joined the fact to two dimensions and grouped by columns of those dimensions. The date dimension is what made "holidays" a one-word filter. The check against an independent computation is the practical test of an ETL job: counts and aggregates must agree with the source after allowing for what the cleaning deliberately removes.

### Step 2: a snowflake

Move the category out of `dim_product` into its own table and join through it.

```python
from analytics_storage import snowflake_product

snowflake_product(con)
snow = units_by_category_weekday(con, snowflake=True, holidays_only=True)
print("snowflake answer equals star answer:", snow == star)
plan_star = con.execute("EXPLAIN SELECT p.category, SUM(f.qty) FROM fact_sales f JOIN dim_product p USING (product_key) GROUP BY 1").fetchall()[0][1]
plan_snow = con.execute("EXPLAIN SELECT c.category, SUM(f.qty) FROM fact_sales f JOIN dim_product_sf p USING (product_key) "
                        "JOIN dim_category c USING (category_key) GROUP BY 1").fetchall()[0][1]
print("joins in the star plan:", plan_star.count("Hash Join"), "| joins in the snowflake plan:", plan_snow.count("Hash Join"))
```

```text
snowflake answer equals star answer: True
joins in the star plan: 1 | joins in the snowflake plan: 2
```

Same answer, one more join. With five categories the repetition a snowflake saves is trivial; it matters when a dimension is huge and its attributes long. Most warehouses accept the repetition and keep the star.

### Step 3: sort order and compression

We pull the fact table's columns out as arrays and count runs, first in arrival order, then sorted by (date, product).

```python
import numpy as np
from analytics_storage import row_at, rle_runs, sort_columns

fact = con.execute("SELECT date_key, product_key, store_key, qty FROM fact_sales").fetch_df()
cols = {c: fact[c].to_numpy() for c in fact.columns}
ordered = sort_columns(cols, ["date_key", "product_key"])

print("runs per column (arrival order):", {c: rle_runs(v) for c, v in cols.items()})
print("runs per column (sorted by date, product):", {c: rle_runs(v) for c, v in ordered.items()})

# One permutation for all columns: the multiset of rows is unchanged, and any row still reads as one row.
as_rows = lambda t: sorted(zip(*[t[c].tolist() for c in t]))
print("same rows after sorting:", as_rows(cols) == as_rows(ordered))
print("first rows:", [row_at(ordered, i) for i in range(3)])

# Sorting each column independently would break rows apart.
broken = {c: np.sort(v) for c, v in cols.items()}
print("independent sorts keep the rows:", as_rows(cols) == as_rows(broken))
```

```text
runs per column (arrival order): {'date_key': 5872, 'product_key': 5728, 'store_key': 4908, 'qty': 4696}
runs per column (sorted by date, product): {'date_key': 366, 'product_key': 4855, 'store_key': 4867, 'qty': 4660}
same rows after sorting: True
first rows: [(20240101, 5, 2, 3), (20240101, 5, 2, 2), (20240101, 10, 3, 2)]
independent sorts keep the rows: False
```

The leading sort column collapses to one run per date (366 of them for 5,893 rows). The second column, product, compresses only within each date, and a column that is not in the key (store) does not compress at all: several thousand runs either way. Sorting each column on its own would compress every column superbly and destroy the rows, as the last line shows. Choosing the key is a design decision: make the column most queries filter by the first.

### Step 4: a column store with a write buffer

`ColumnStore` keeps sorted column segments plus a row buffer. We insert part of the facts, flush, insert more without flushing, and check a range-sum query against pandas before and after the flush. Then we count the bytes an in-place insert into a sorted column file would rewrite against the buffered path.

```python
import numpy as np
from analytics_storage import ColumnStore, bytes_in_place_insert

data = con.execute("SELECT date_key, product_key, qty, net_price FROM fact_sales").fetch_df()
names = list(data.columns)
store = ColumnStore(names, sort_key="date_key", width=8)
rows = [tuple(float(x) for x in r) for r in data.itertuples(index=False)]
for r in rows[:4000]:
    store.insert(r)
store.flush()
for r in rows[4000:]:
    store.insert(r)                                              # these stay in the in-memory buffer

lo, hi = 20240301, 20240331
truth = float(data.net_price[(data.date_key >= lo) & (data.date_key <= hi)].sum())
print(f"segments {len(store.segments)}, buffered rows {len(store.buffer)}, total rows {store.n_rows()}")
print(f"March revenue with part of the data in the buffer: {store.sum_where('net_price', (lo, hi)):.2f} (pandas {truth:.2f})")
store.flush()
print(f"after the flush (segments {len(store.segments)}): {store.sum_where('net_price', (lo, hi)):.2f}")
store.compact()
print(f"after compaction (segments {len(store.segments)}): {store.sum_where('net_price', (lo, hi)):.2f}")

rng = np.random.default_rng(0)
n = 4000
in_place = sum(bytes_in_place_insert(n + i, 4, 8, int(rng.integers(0, n + i))) for i in range(500))
buffered = 500 * 4 * 8
print(f"bytes rewritten to add 500 rows to {n}: in place {in_place / 1e6:.1f} MB, buffered flush {buffered / 1e3:.0f} kB")
```

```text
segments 1, buffered rows 1893, total rows 5893
March revenue with part of the data in the buffer: 15600.76 (pandas 15600.76)
after the flush (segments 2): 15600.76
after compaction (segments 1): 15600.76
bytes rewritten to add 500 rows to 4000: in place 32.4 MB, buffered flush 16 kB
```

The query is right at every stage: it reads each segment and the buffer and adds them. In-place inserts into sorted column files rewrite about half the table per row; the buffered path writes each row once as it is flushed (and once more at compaction). This is why column stores are fast to scan and acceptable at bulk loads, and why a stream of single-row updates is their worst case.

### Step 5: a data cube as a materialised view

Build a (date, product) grid of revenue. Then roll up along one axis and compare with SQL `GROUP BY`, show the question a cube cannot answer, and maintain it incrementally.

```python
from analytics_storage import build_cube, cube_can_answer, cube_insert

f = con.execute("SELECT f.date_key, f.product_key, f.net_price, d.date FROM fact_sales f JOIN dim_date d USING (date_key)").fetch_df()
day = (f["date"].astype("datetime64[ns]") - np.datetime64("2024-01-01")).dt.days.to_numpy()
cube = build_cube(day, f.product_key.to_numpy(), f.net_price.to_numpy(), 366, 40)
print("cube shape (dates x products):", cube.shape, "| cells:", cube.size, "| fact rows:", len(f))

per_product = cube.sum(axis=0)
sql = np.array([v for _, v in con.execute("SELECT product_key, SUM(net_price) FROM fact_sales GROUP BY 1 ORDER BY 1").fetchall()])
print("roll-up over dates equals GROUP BY product:", bool(np.allclose(per_product, sql)))
print("grand total from the cube:", round(float(cube.sum()), 2), "| from SQL:", round(float(sql.sum()), 2))
print("answerable from the cube? revenue by product:", cube_can_answer({"date", "product"}, {"product"}),
      "| revenue by store region:", cube_can_answer({"date", "product"}, {"region"}))

before = cube.copy()
cube_insert(cube, 10, 3, 25.0)
recomputed = build_cube(np.append(day, 10), np.append(f.product_key.to_numpy(), 3), np.append(f.net_price.to_numpy(), 25.0), 366, 40)
print("incremental update equals recomputation:", bool(np.allclose(cube, recomputed)), "| cells changed:", int((cube != before).sum()))
```

```text
cube shape (dates x products): (366, 40) | cells: 14640 | fact rows: 5893
roll-up over dates equals GROUP BY product: True
grand total from the cube: 185018.08 | from SQL: 185018.08
answerable from the cube? revenue by product: True | revenue by store region: False
incremental update equals recomputation: True | cells changed: 1
```

A 366 by 40 grid has 14,640 cells, more than twice the 5,893 facts: with sparse data a cube can be larger than the table it summarises, and it grows with the product of the dimensions' sizes. Roll-ups are a sum along an axis; the total comes for free. The cube answers "by product" and "by day" instantly, and cannot answer "by store region" at all, since region never entered it. Maintenance on insert touches one cell here; a cube that also stores its roll-ups touches one cell per level.

## Use it

DuckDB can compute the same grid and all its roll-ups in one statement with `GROUP BY CUBE`, and `ROLLUP` for hierarchies such as year, month, day. Parquet files record minimum and maximum values per row group, so a file sorted by date lets a range filter skip whole groups.

```python
import os, tempfile
import pyarrow.parquet as pq

cube_sql = con.execute("SELECT date_key, product_key, SUM(net_price) FROM fact_sales GROUP BY CUBE (date_key, product_key)").fetchall()
nulls = lambda r: (r[0] is None, r[1] is None)
print("CUBE rows:", len(cube_sql), "| per (date, product) cell:", sum(nulls(r) == (False, False) for r in cube_sql),
      "| per date:", sum(nulls(r) == (False, True) for r in cube_sql), "| per product:", sum(nulls(r) == (True, False) for r in cube_sql),
      "| grand total:", sum(nulls(r) == (True, True) for r in cube_sql))
rollup = con.execute("SELECT d.month, d.weekday, SUM(f.qty) FROM fact_sales f JOIN dim_date d USING (date_key) GROUP BY ROLLUP (d.month, d.weekday)").fetchall()
print("ROLLUP (month, weekday) rows:", len(rollup), "= 12 * 7 cells + 12 monthly subtotals + 1 total =", 12 * 7 + 12 + 1)
import pyarrow as pa

tmp = tempfile.mkdtemp()
facts_df = con.execute("SELECT * FROM fact_sales").fetch_df()
for label, df in [("arrival order", facts_df), ("sorted by date", facts_df.sort_values("date_key", kind="stable"))]:
    path = os.path.join(tmp, label.replace(" ", "_") + ".parquet")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, row_group_size=500)
    meta = pq.ParquetFile(path).metadata
    col = meta.schema.names.index("date_key")
    spans = [(meta.row_group(g).column(col).statistics.min, meta.row_group(g).column(col).statistics.max)
             for g in range(meta.num_row_groups)]
    hit = sum(not (hi < 20240301 or lo > 20240331) for lo, hi in spans)
    print(f"{label}: {meta.num_row_groups} row groups, {hit} overlap March and must be read")
```

```text
CUBE rows: 5262 | per (date, product) cell: 4855 | per date: 366 | per product: 40 | grand total: 1
ROLLUP (month, weekday) rows: 97 = 12 * 7 cells + 12 monthly subtotals + 1 total = 97
arrival order: 12 row groups, 12 overlap March and must be read
sorted by date: 12 row groups, 2 overlap March and must be read
```

Row groups sorted by date have narrow, mostly disjoint date ranges, so a March query reads two of the twelve; in arrival order every group spans the whole year and none can be skipped. This is the same effect as sorted column segments, delivered by file statistics. Product names for real systems (Snowflake, BigQuery, Redshift, ClickHouse and others) and their engines change; the model of sorted, compressed column segments with a write buffer and file statistics carries over.

## Common mistakes

1. **Analytics on the production database.** A long scan holds resources the application needs. Copy the data out first (replica, warehouse, or stream).
2. **Trusting an ETL job without reconciliation.** Compare counts and totals with the source and explain every difference (here: the dirty rows).
3. **Storing dates as strings and computing weekday or holiday in every query.** Build a date dimension once.
4. **Sorting a column store by the wrong key.** The first sort column is the only one that compresses fully and the only one range filters can skip by; choose it from the real queries.
5. **Single-row updates against a column store.** Batch them; its write path is built for bulk loads.
6. **A cube built over dimensions nobody queries, or too many dimensions.** The size is the product of the dimension sizes, and the cube cannot answer questions along any dimension left out. Keep the raw facts as well.

## Summary

- OLTP serves many small reads and writes of current state; OLAP scans huge numbers of rows over few columns. A warehouse is a separate, read-only copy loaded by ETL (or ELT), so analytics does not disturb the application.
- A star schema has a fact table (events with measures and keys) surrounded by dimension tables; a date dimension makes calendar questions easy. A snowflake normalises the dimensions further at the cost of extra joins.
- Column stores read only the needed columns and compress sorted, low-cardinality columns with run-length encoding. Rows are sorted as wholes; the first sort column compresses best, later ones less; replicas may keep different sort orders.
- Writes go to an in-memory buffer and are flushed to new sorted segments; queries read both. In-place insertion into sorted column files is too expensive.
- A materialised view is a cached query result that must be maintained; a data cube is a grid of aggregates that makes known roll-ups instant and cannot answer questions along other dimensions.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- <a id="references"></a>Kleppmann, M. (2017). *Designing Data-Intensive Applications*, chapter 3. O'Reilly.
- Codd, E. F., Codd, S. B. and Salley, C. T. (1993). Providing OLAP (on-line analytical processing) to user-analysts: an IT mandate. Technical report.
- Kimball, R. and Ross, M. (2013). *The Data Warehouse Toolkit* (3rd ed.). Wiley.
- Gray, J. et al. (1997). Data cube: a relational aggregation operator generalizing group-by, cross-tab, and sub-totals. *Data Mining and Knowledge Discovery* 1(1), 29-53.
- Stonebraker, M. et al. (2005). C-Store: a column-oriented DBMS. *Proceedings of VLDB 2005*, 553-564.
- O'Neil, P., Cheng, E., Gawlick, D. and O'Neil, E. (1996). The log-structured merge-tree (LSM-tree). *Acta Informatica* 33(4), 351-385.
