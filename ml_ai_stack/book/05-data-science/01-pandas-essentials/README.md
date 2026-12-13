# 5.1 pandas essentials

> Track: **Core** · Time: ~75 min · Prerequisites: [0.4 Python basics](../../00-start-here/04-python-basics/README.md), [0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md). Helpful: [1.8 SQL and relational databases](../../01-cs-foundations/08-sql-and-databases/README.md)
>
> You will be able to: load a CSV into a DataFrame, select rows and columns by label and by position, compute new columns without loops, summarize with groupby, combine tables with merge, reshape between wide and long form, and avoid the pandas 3 copy-on-write and string-dtype traps.

**Origin.** Wes McKinney started pandas in 2008 while working at the investment firm AQR Capital Management and released it as open source in 2009; he described its design in a 2010 SciPy conference paper ([McKinney 2010](#references)). The "split-apply-combine" view of grouping that pandas follows was named by Hadley Wickham ([Wickham 2011](#references)).

## Why this matters

Almost every ML project starts with a table: one row per customer, transaction, patient, or image, one column per measurement. Before any model sees it you must load it, check the types, drop or fix bad rows, join in data from other tables, and compute features such as "total spend per customer in the last 30 days". pandas is the standard Python tool for this. If you do not understand how it aligns rows by label, a merge can silently duplicate rows, an addition can silently produce missing values, and an assignment can silently do nothing.

## Intuition

A **DataFrame** is a table: a set of named columns of equal length that share one row **index** (the row labels). Each column is a **Series**: a one-dimensional array of values with a single type (its **dtype**) plus that same index.

Our running example is a café's order log, [`data/orders.csv`](data/orders.csv), ten rows like these:

| order_id | customer_id | date | product | quantity | unit_price |
| --- | --- | --- | --- | --- | --- |
| 101 | 1 | 2024-01-03 | coffee | 2 | 3.50 |
| 102 | 2 | 2024-01-03 | tea | 1 | 2.80 |
| 103 | 1 | 2024-01-04 | cake | 1 | 4.20 |

Most questions about such a table are one of five operations:

1. **Select**: which rows and columns? ("orders of coffee")
2. **Compute**: a new column from old ones, row by row, without writing a loop ("revenue = quantity × unit_price")
3. **Group and aggregate**: one number per group ("revenue per customer")
4. **Join**: bring in columns from another table by a shared key ("the customer's city")
5. **Reshape**: change which values are rows and which are columns ("one column per product")

We will write each from scratch on plain Python lists of dicts, then do the same in pandas and check that the answers agree.

## The idea, precisely

**Series.** A Series `s` is a pair (index, values): `s.index` holds n labels and `s.values` holds n values of one dtype. `s["b"]` looks up by label, `s.iloc[1]` by position.

**DataFrame.** A DataFrame `df` has a row index of n labels, a column index of m names, and m columns, each a Series of length n with its own dtype. `df.shape == (n, m)`.

**Alignment.** Arithmetic between two Series matches values by label, not by position. The result's index is the union of both indexes; a label present in only one side gets a missing value (`NaN`). This is the rule that surprises people most, and it is also what makes `df["a"] + df["b"]` safe after you have sorted or filtered one of them.

**Selection rules.**

| Expression | Selects | Note |
| --- | --- | --- |
| `df["col"]` | one column as a Series | |
| `df[["a", "b"]]` | several columns as a DataFrame | |
| `df[mask]` | rows where a boolean Series is True | `mask` is aligned on the index |
| `df.loc[rows, cols]` | by **label** | slices include both ends: `df.loc[0:2]` gives labels 0, 1, 2 |
| `df.iloc[rows, cols]` | by **position** | slices exclude the end, like Python: `df.iloc[0:2]` gives positions 0, 1 |

**Missing values.** pandas marks a missing number as `NaN` (a floating-point "not a number"), a missing timestamp as `NaT`, and a missing value in the new nullable dtypes as `pd.NA`. `isna()` finds all of them. An integer column with a missing value becomes `float64`, because NumPy integers cannot hold `NaN`.

**Split-apply-combine.** `df.groupby("k")["v"].agg(f)` splits the rows into groups by the value of column `k`, applies `f` to each group's `v` values, and combines the results into a Series indexed by the distinct keys (sorted by default). Rows whose key is missing are dropped by default (`dropna=True`).

**Joins.** `left.merge(right, on="k", how=...)` pairs every left row with every right row that has the same key, as an SQL join does. `how="inner"` keeps only matched keys, `"left"` keeps every left row, `"right"` every right row, `"outer"` every row of both. If a key appears a times on the left and b times on the right, the result has a·b rows for that key. That multiplication is how a join "explodes".

**Tidy data.** A table is tidy when each variable is a column, each observation a row ([Wickham 2014](#references)). `melt` turns a wide table (one column per product) into a long one (a `product` column and a `value` column); `pivot_table` goes back.

### What changed in pandas 3

This book pins pandas 3.1. Two defaults changed in pandas 3.0 and both matter for code you will find online, most of which was written for pandas 1.x or 2.x:

1. **Copy-on-Write (CoW) is always on.** Every indexing result behaves as its own copy. Modifying it never changes the DataFrame it came from. pandas avoids the actual copy until one side is written to, so this costs little memory. The old `SettingWithCopyWarning` is gone, and "chained assignment" such as `df["col"][0] = 5` never modifies `df`; pandas emits a `ChainedAssignmentError` warning instead. Write `df.loc[0, "col"] = 5`.
2. **Text columns get the `str` dtype**, not `object`. It is a dedicated string type (`StringDtype`, stored with PyArrow when PyArrow is installed) that only holds strings and uses `NaN` for missing values. Code that tests `dtype == object` to find text columns no longer finds them; use `pd.api.types.is_string_dtype`.

A smaller change you will see below: `read_csv(..., parse_dates=...)` and `pd.to_datetime` on strings now produce `datetime64[us]` (microsecond resolution) instead of always `datetime64[ns]`.
### Beyond rectangular data

A DataFrame is a rectangle: one row per thing, one column per attribute. Not all data arrives that way. Three common shapes, and how each is usually flattened into a table before modelling:

- **Time series** are values indexed by time, where order matters and neighbours are related. The natural container is a Series or DataFrame with a `DatetimeIndex`, so slicing by date, resampling (hourly to daily) and shifting all work on labels. To feed a model, each row becomes one time step with columns built from the past: lagged values, rolling means, calendar fields ([6.19](../../06-classical-ml/19-time-series-forecasting/README.md)).
- **Graphs** are nodes connected by edges (a social network, a road map, a table of who bought what). Store them as an *edge table* with one row per edge (`source`, `target`, optionally a weight) plus a *node table* with one row per node. Tabular models then use node-level features such as degree, a PageRank score or an average of the neighbours' attributes ([1.4](../../01-cs-foundations/04-graphs-and-search/README.md); graph neural networks learn those features instead, [9.12](../../09-architectures/12-graph-neural-networks/README.md)).
- **Spatial data** has two views. In the *object* view each thing (a store, a road, a city boundary) is a row with coordinates or a shape. In the *field* view a quantity is defined everywhere, stored as a grid of values (a raster: satellite pixels, elevation, rainfall). Flatten objects into columns of coordinates and derived distances (to the nearest competitor, to the city centre); flatten fields by sampling the grid at each object's location, or by treating each cell as a row with its row, column and neighbouring values.

The common move is to decide what one row means, then compute from the structured data whatever the model needs as columns. Doing it with care also avoids leakage: for a time series, every feature must use only information from before the row's own time.


## Build it

The from-scratch versions live in [`src/pandas_from_scratch.py`](src/pandas_from_scratch.py). A table is a list of dicts, one dict per row.

### Step 1: load and select

```python
from pandas_from_scratch import read_csv_rows, select

orders = read_csv_rows("data/orders.csv")
customers = read_csv_rows("data/customers.csv")
print(len(orders), "orders; first row:", orders[0])

coffee = select(orders, lambda r: r["product"] == "coffee", ["order_id", "quantity"])
print(coffee)
```

Expected output:

```text
10 orders; first row: {'order_id': 101, 'customer_id': 1, 'date': '2024-01-03', 'product': 'coffee', 'quantity': 2, 'unit_price': 3.5}
[{'order_id': 101, 'quantity': 2}, {'order_id': 104, 'quantity': 3}, {'order_id': 106, 'quantity': 1}, {'order_id': 108, 'quantity': 1}]
```

`read_csv_rows` had to guess a type for every field, the same job `pd.read_csv` does. It guessed `date` is text: nothing in a CSV file says otherwise.

### Step 2: compute a column

Revenue per order is quantity times unit price. On rows, that is a loop.

```python
for r in orders:
    r["revenue"] = round(r["quantity"] * r["unit_price"], 2)
print([r["revenue"] for r in orders])
```

Expected output:

```text
[7.0, 2.8, 4.2, 10.5, 5.6, 3.5, 8.4, 3.5, 8.4, 4.2]
```

The `round` is there because 3 × 2.8 is 8.399999999999999 in floating point ([1.7 Floating point](../../01-cs-foundations/07-floating-point/README.md)).

### Step 3: split, apply, combine

```python
from pandas_from_scratch import group_aggregate

revenue_by_customer = group_aggregate(orders, by="customer_id", column="revenue",
                                      func=lambda v: round(sum(v), 2))
orders_by_product = group_aggregate(orders, by="product", column="order_id", func=len)
print(revenue_by_customer)
print(orders_by_product)
```

Expected output:

```text
{1: 19.6, 2: 10.5, 3: 18.9, 4: 3.5, 6: 5.6}
{'cake': 3, 'coffee': 4, 'tea': 3}
```

One pass over the rows builds a dict from key to list of values (split), then `func` runs on each list (apply), then the results become one dict (combine). The cost is O(n) for n rows plus the cost of `func`.

### Step 4: join with a hash table

The order table has `customer_id`; the city lives in the customer table. A **hash join** puts one table into a dict keyed by the join key (build phase), then looks up each row of the other table (probe phase). That is O(n + m + output) instead of the O(n·m) of comparing every pair.

```python
from pandas_from_scratch import hash_join

inner = hash_join(orders, customers, on="customer_id", how="inner")
left = hash_join(orders, customers, on="customer_id", how="left")
print(len(inner), "inner rows,", len(left), "left rows")
print({k: left[4][k] for k in ("order_id", "customer_id", "name", "city")})
```

Expected output:

```text
9 inner rows, 10 left rows
{'order_id': 105, 'customer_id': 6, 'name': None, 'city': None}
```

Order 105 belongs to customer 6, who is not in the customer table. The inner join drops it; the left join keeps it with empty customer columns. Customer 5 (Eli) has no orders, so neither join shows Eli. Choosing the join type is a data decision: an inner join here would quietly lose 5.60 of revenue.

### Step 5: reshape and align

```python
from pandas_from_scratch import align_add, melt_rows

wide = [{"day": "Mon", "coffee": 12, "tea": 5}, {"day": "Tue", "coffee": 9, "tea": 7}]
print(melt_rows(wide, id_col="day", value_cols=["coffee", "tea"], var_name="product", value_name="cups"))

print(align_add({"a": 1.0, "b": 2.0}, {"b": 10.0, "c": 20.0}))
```

Expected output:

```text
[{'day': 'Mon', 'product': 'coffee', 'cups': 12}, {'day': 'Tue', 'product': 'coffee', 'cups': 9}, {'day': 'Mon', 'product': 'tea', 'cups': 5}, {'day': 'Tue', 'product': 'tea', 'cups': 7}]
{'a': None, 'b': 12.0, 'c': None}
```

`align_add` is the alignment rule from above: labels are matched, and a label on only one side has no sum.

## Use it

### Load and inspect

```python
import pandas as pd

df = pd.read_csv("data/orders.csv", parse_dates=["date"])
print(df.shape)
print(df.dtypes)
print(df.head(3))
```

Expected output:

```text
(10, 6)
order_id                int64
customer_id             int64
date           datetime64[us]
product                   str
quantity                int64
unit_price            float64
dtype: object
   order_id  customer_id       date product  quantity  unit_price
0       101            1 2024-01-03  coffee         2         3.5
1       102            2 2024-01-03     tea         1         2.8
2       103            1 2024-01-04    cake         1         4.2
```

The default index is 0, 1, ..., n − 1. `product` has the pandas 3 `str` dtype; under pandas 2 it would print `object`. The first thing to do with any new table is exactly this: shape, dtypes, a few rows.

### Select

```python
print(df.loc[df["product"] == "coffee", ["order_id", "quantity"]])
print(df.loc[0:2, "product"].tolist(), df.iloc[0:2]["product"].tolist())
print(df.loc[(df["quantity"] >= 2) & (df["unit_price"] > 3), "order_id"].tolist())
```

Expected output:

```text
   order_id  quantity
0       101         2
3       104         3
5       106         1
7       108         1
['coffee', 'tea', 'cake'] ['coffee', 'tea']
[101, 104, 107]
```

The label slice `0:2` included label 2; the position slice did not. Combine conditions with `&`, `|`, `~` and parentheses: Python's `and`/`or` do not work on Series, and `&` binds tighter than `>=`.

### Compute without loops

```python
df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)
df = df.assign(weekday=df["date"].dt.day_name())
print(df[["order_id", "revenue", "weekday"]].head(3))
```

Expected output:

```text
   order_id  revenue    weekday
0       101      7.0  Wednesday
1       102      2.8  Wednesday
2       103      4.2   Thursday
```

`df["quantity"] * df["unit_price"]` multiplies the two whole columns at once: the loop runs in compiled NumPy code, which is usually 10 to 100 times faster than a Python loop. This is called **vectorization**. `.dt` and `.str` give vectorized date and text methods.

### Group and aggregate

```python
by_customer = df.groupby("customer_id")["revenue"].sum().round(2)
print(by_customer.to_dict() == revenue_by_customer)

summary = df.groupby("product").agg(orders=("order_id", "count"),
                                    units=("quantity", "sum"),
                                    revenue=("revenue", "sum"))
print(summary)
```

Expected output:

```text
True
         orders  units  revenue
product                        
cake          3      4     16.8
coffee        4      7     24.5
tea           3      6     16.8
```

"Named aggregation" (`new_name=(column, function)`) produces readable column names in one step. The group keys become the index; `.reset_index()` turns them back into a column.

### Join

```python
cust = pd.read_csv("data/customers.csv")
joined = df.merge(cust, on="customer_id", how="left", validate="many_to_one", indicator=True)
print(len(joined), joined["_merge"].value_counts().to_dict())
print(joined.groupby("city", dropna=False)["revenue"].sum().round(2))
```

Expected output:

```text
10 {'both': 9, 'left_only': 1, 'right_only': 0}
city
Faro       3.5
Lisbon    38.5
Porto     10.5
NaN        5.6
Name: revenue, dtype: float64
```

Three habits worth copying. `validate="many_to_one"` makes pandas raise an error if a customer id appears twice in `cust`, which would otherwise duplicate orders silently. `indicator=True` adds a `_merge` column that tells you which rows found a partner. And `dropna=False` kept the 5.60 from the unknown customer visible; the default would have dropped it from the city totals.

### Reshape

```python
daily = df.pivot_table(index="date", columns="product", values="quantity", aggfunc="sum", fill_value=0)
print(daily)
long = daily.reset_index().melt(id_vars="date", var_name="product", value_name="quantity")
print(long.shape, int(long["quantity"].sum()) == int(df["quantity"].sum()))
```

Expected output:

```text
product     cake  coffee  tea
date                         
2024-01-03     0       2    1
2024-01-04     1       0    0
2024-01-05     0       3    2
2024-01-06     2       1    0
2024-01-07     0       1    0
2024-01-08     1       0    3
(18, 3) True
```

The wide table is easy to read; the long table (6 dates × 3 products = 18 rows) is what `groupby`, plotting libraries, and most models want.

### Alignment and copy-on-write in pandas 3

```python
import warnings

a = pd.Series([1.0, 2.0], index=["a", "b"])
b = pd.Series([10.0, 20.0], index=["b", "c"])
print((a + b).to_dict())
print(a.add(b, fill_value=0).to_dict())

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    df["quantity"][0] = 99                     # chained assignment: modifies a temporary copy
print(df.loc[0, "quantity"], [w.category.__name__ for w in caught])

df.loc[0, "quantity"] = 99                     # one step: modifies df
print(df.loc[0, "quantity"])

sub = df[df["product"] == "tea"]
sub.loc[:, "quantity"] = 0                     # sub is its own object under CoW
print(df.loc[df["product"] == "tea", "quantity"].tolist())
```

Expected output:

```text
{'a': nan, 'b': 12.0, 'c': nan}
{'a': 1.0, 'b': 12.0, 'c': 20.0}
2 ['ChainedAssignmentError']
99
[1, 2, 3]
```

Under copy-on-write the rule is simple: **the only way to change a DataFrame is to assign to it directly** (`df[...] = ...`, `df.loc[...] = ...`). Anything you derive from it, filtered rows included, is independent.

### Text columns are `str`

```python
print(df["product"].dtype, df["product"].dtype == object, pd.api.types.is_string_dtype(df["product"]))
print(df["product"].str.upper().head(2).tolist())
```

Expected output:

```text
str False True
['COFFEE', 'TEA']
```

## Common mistakes

- **Chained assignment.** `df[df.x > 0]["y"] = 1` or `df["y"][i] = 1` never modifies `df` in pandas 3. Use one `.loc` call: `df.loc[df.x > 0, "y"] = 1`.
- **Exploding joins.** Merging on a key that is not unique on the side you assumed multiplies rows. Check `len()` before and after, and pass `validate="one_to_one"` or `"many_to_one"`.
- **Losing rows to missing keys.** `groupby` drops rows whose key is missing; inner joins drop unmatched rows. Both are silent. Use `dropna=False` and `indicator=True` while exploring.
- **Looping over rows.** `for i, row in df.iterrows()` builds a Series per row and is slow on large tables. Write the column expression instead, or use `groupby`, `merge`, `np.where`, or `.map`.
- **Testing `dtype == object` to find text.** In pandas 3 text columns have dtype `str`. Use `df.select_dtypes(include="str")` or `pd.api.types.is_string_dtype`.

## Summary

- A DataFrame is named columns of one dtype each, sharing a row index; operations between Series align on that index.
- `.loc` selects by label (inclusive slices), `.iloc` by position (exclusive slices), a boolean Series selects rows.
- `groupby(...).agg(...)` is split-apply-combine; `merge` is an SQL join implemented with a hash table, and its row count multiplies on duplicate keys.
- `melt` makes tables long, `pivot_table` makes them wide; long (tidy) is what most tools expect.
- pandas 3: copy-on-write is always on (assign with one `.loc` call), and text columns have the `str` dtype.
- Time series, graphs and spatial data are not rectangles. Decide what one row is, then flatten: lags and rolling windows for time, edge and node tables with degree-style features for graphs, coordinates and distances (object view) or sampled grid values (field view) for space.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61. https://doi.org/10.25080/Majora-92bf1922-00a
- McKinney, W. (2022). *Python for Data Analysis*, 3rd ed. O'Reilly. https://wesmckinney.com/book/
- Wickham, H. (2011). The split-apply-combine strategy for data analysis. *Journal of Statistical Software*, 40(1), 1–29. https://doi.org/10.18637/jss.v040.i01
- Wickham, H. (2014). Tidy data. *Journal of Statistical Software*, 59(10), 1–23. https://doi.org/10.18637/jss.v059.i10
- pandas development team. Copy-on-Write (CoW) and Migration guide for the new string data type, pandas 3 documentation. https://pandas.pydata.org/docs/user_guide/copy_on_write.html and https://pandas.pydata.org/docs/user_guide/migration-3-strings.html
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 2, "End-to-End Machine Learning Project" (loading and inspecting data with pandas).
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 1, section "Nonrectangular Data Structures".
