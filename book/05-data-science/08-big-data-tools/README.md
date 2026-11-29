# 5.8 Big data tools: DuckDB and Spark

> Track: **Deep** · Time: ~90 min · Prerequisites: [5.7 File formats and data pipelines](../07-file-formats-and-pipelines/README.md), [1.8 SQL and databases](../../01-cs-foundations/08-sql-and-databases/README.md)
>
> You will be able to: decide whether a dataset is "big" for your machine, process data larger than memory by streaming it in batches and merging partial results, explain what partition pruning, projection pushdown and a shuffle are, query partitioned Parquet with DuckDB SQL, and read the equivalent Spark code.

**Origin.** Google's MapReduce paper described how to spread a computation over thousands of machines by writing only a map function and a reduce function ([Dean & Ghemawat 2004](#references)). Apache Spark, from Matei Zaharia's group at UC Berkeley, kept the data in memory between steps and tracked how to recompute lost pieces ([Zaharia et al. 2012](#references)). Going the other way, the CWI database group in Amsterdam showed that processing columns in batches of values, rather than one row at a time, makes analytical queries many times faster on a single CPU ([Boncz, Zukowski & Nes 2005](#references)); DuckDB, an analytical database that runs inside your Python process, is built on that idea ([Raasveldt & Mühleisen 2019](#references)).

## Why this matters

Sooner or later a `pd.read_csv` call ends with a memory error, or a feature pipeline that took a minute on a sample takes an afternoon on the full table. "Big data" is not a number of gigabytes; it is the point where the obvious approach stops working on your machine. The useful question is which of three levers to pull. *Read less*: only the columns and files the query needs. *Process in pieces*: stream the data through memory and keep only a small running summary. *Use more machines*: split the work, which brings a communication cost called the shuffle. Most ML teams need the first two far more often than the third, and a modern single machine with a columnar engine handles much more data than people expect. This chapter builds each lever from scratch, then shows the tools that package them.

## Intuition

You must count how many customers each of five shops served, from a stack of 8 boxes of receipts too large to spread on your desk. You would not carry all boxes to one table. Instead each box is processed alone, producing a five-number tally, and the tallies are added. That works because *counting is decomposable*: the answer for the whole is a simple function of the answers for the parts. Averages need a pair (sum, count) per part, not the part's average. The median does not decompose at all: no small summary of each box allows the median of all boxes to be computed exactly.

If the boxes must be sorted by customer name instead, tallying will not do. Each box is sorted separately into a run, the runs are stored, and then they are merged. That is an **external sort**, and it is how databases sort more data than memory holds.

If you have eight helpers, give each one box. Each makes a tally; then one person adds the eight tallies. When the tallies are by shop and there are many shops, each helper must hand every other helper the numbers for the shops they are responsible for: that is the **shuffle**, and in a real cluster it means sending data over the network, the slowest step. Doing as much counting as possible *before* handing numbers over (the **combiner**) shrinks the shuffle.

```mermaid
flowchart LR
    subgraph Map
      M1["mapper 1<br/>box 1"] 
      M2["mapper 2<br/>box 2"]
      M3["mapper 3<br/>box 3"]
    end
    M1 -->|"combine locally"| S{{"shuffle by hash(key)"}}
    M2 -->|"combine locally"| S
    M3 -->|"combine locally"| S
    S --> R1["reducer A<br/>keys 0..k"]
    S --> R2["reducer B<br/>other keys"]
```

## The idea, precisely

### Decomposable aggregates

An aggregate is **decomposable** if there is a small summary s(part) and a merge operation ⊕ such that the aggregate of the whole equals the one computed from s(part₁) ⊕ s(part₂) ⊕ ... in any order and grouping. Examples:

| Aggregate | Summary of a part | Merge |
| --- | --- | --- |
| count, sum | the number itself | add |
| min, max | the number itself | min, max |
| mean | (count, sum) | add both, divide at the end |
| variance | (count, mean, M2) | formula below |
| distinct count, median, quantiles | no exact small summary | approximate sketches, or sort |

M2 is the sum of squared deviations from the part's own mean. Two parts with (nₐ, meanₐ, M2ₐ) and (n_b, mean_b, M2_b) merge exactly, as shown by Chan, Golub and LeVeque ([Chan et al. 1979](#references)), into

```text
n    = nₐ + n_b
mean = meanₐ + δ * n_b / n,                         δ = mean_b - meanₐ
M2   = M2ₐ + M2_b + δ² * nₐ * n_b / n
variance (sample) = M2 / (n - 1)
```

The formula avoids computing Σx² − (Σx)²/n, which loses precision to cancellation when values are large and their spread is small ([1.7 Floating point](../../01-cs-foundations/07-floating-point/README.md)).

### Why columnar engines are fast

A query like `SELECT country, avg(amount) FROM events` needs two columns out of six. In a columnar file ([5.7](../07-file-formats-and-pipelines/README.md)) the other four are never read: **projection pushdown**. A condition like `event_date >= '2024-01-07'` can skip data using the file's layout: with hive partitioning the date is in the folder name, so the engine skips whole folders (**partition pruning**), and Parquet statistics let it skip row groups whose min/max cannot match (**predicate pushdown**). What it does read is processed in **vectorised** batches of a thousand or so values: one function call per batch, not per row, so the CPU works on data in cache, in tight loops, instead of paying interpreter overhead for every row.

### Distributed execution

A distributed engine splits a dataset into **partitions** and runs tasks on partitions in parallel. Operations are either **narrow** (each output partition depends on one input partition: filter, map, select) or **wide** (an output partition needs data from many input partitions: group by, join, sort), and a wide operation needs a shuffle: data is hashed by key and sent to the machine that owns that key. Spark builds a **lazy** plan, a directed acyclic graph of transformations, and runs it only when an action such as `count()` or `write` asks for a result; that lets its optimiser reorder and fuse steps, push filters down and choose the join strategy ([Armbrust et al. 2015](#references)). A small table joined to a large one is best **broadcast** to every machine, avoiding the shuffle of the large one. A **skewed** key (one country with 30% of the rows) makes one task do much more than the rest, so the whole stage waits for it.

## Build it

The code is in [`src/bigdata_tools.py`](src/bigdata_tools.py).

### Step 1: a table that is awkward to handle

Two million events over 8 days, written as hive-partitioned Parquet (one folder per day).

```python
import datetime
import pathlib
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
from bigdata_tools import make_event_data, write_partitioned

work = pathlib.Path(tempfile.mkdtemp())
table = make_event_data(2_000_000)
write_partitioned(table, work / "events", ["event_date"])

files = sorted((work / "events").rglob("*.parquet"))
disk_mb = sum(f.stat().st_size for f in files) / 1e6
print("rows:", table.num_rows, " columns:", table.column_names)
print(f"in memory as Arrow: {table.nbytes / 1e6:.1f} MB   on disk as Parquet: {disk_mb:.1f} MB in {len(files)} files")
print("folders:", sorted(p.name for p in (work / "events").iterdir())[:3], "...")
print(f"as a pandas DataFrame: {table.to_pandas().memory_usage(deep=True).sum() / 1e6:.1f} MB")
```

Expected output:

```text
rows: 2000000  columns: ['event_date', 'country', 'user_id', 'amount', 'latency_ms', 'status']
in memory as Arrow: 80.2 MB   on disk as Parquet: 36.6 MB in 8 files
folders: ['event_date=2024-01-01', 'event_date=2024-01-02', 'event_date=2024-01-03'] ...
as a pandas DataFrame: 168.2 MB
```

The data is small enough to work with here, which is the point: every technique below is checked against the in-memory answer. On a 20 GB table the in-memory answer would not exist and the checks would be the only evidence. Note that Parquet is about half the Arrow size, and the pandas copy is larger than the Arrow table, because string columns become Python objects (the exact figure depends on the pandas version). As a rule of thumb, plan for several times the file size in RAM when loading with pandas.

### Step 2: stream, summarise, merge

Compute the mean and standard deviation of `amount` for each country without ever holding the table: read record batches of 100,000 rows, summarise each, and merge the summaries.

```python
from bigdata_tools import StreamStats, grouped_stats_streaming

parts = ds.partitioning(pa.schema([("event_date", pa.date32())]), flavor="hive")
dataset = ds.dataset(work / "events", format="parquet", partitioning=parts)

# merging two halves equals processing everything at once
x = np.random.default_rng(0).lognormal(3, 0.8, 100_000)
whole, left, right = StreamStats.of(x), StreamStats.of(x[:30_000]), StreamStats.of(x[30_000:])
merged = left.merge(right)
print("merge exact:", np.isclose(merged.mean, x.mean()), np.isclose(merged.variance(), x.var(ddof=1)))

batches = dataset.to_batches(columns=["country", "amount"], batch_size=100_000)
stats = grouped_stats_streaming(batches, "country", "amount")

full = table.to_pandas()
ref = full.groupby("country")["amount"].agg(["count", "mean", "std"])
print("country      n     mean      std   agrees with pandas to 1e-9")
for c in sorted(stats):
    s = stats[c]
    diff = max(abs(s.mean - ref.loc[c, "mean"]), abs(s.variance() ** 0.5 - ref.loc[c, "std"]))
    print(f"{c:7} {s.n:7} {s.mean:8.3f} {s.variance() ** 0.5:8.3f}   {diff < 1e-9}")

largest = max(b.nbytes for b in dataset.to_batches(columns=["country", "amount"], batch_size=100_000))
print(f"largest batch held: {largest / 1e6:.2f} MB; the same two columns whole: "
      f"{table.select(['country', 'amount']).nbytes / 1e6:.1f} MB")
```

Expected output:

```text
merge exact: True True
country      n     mean      std   agrees with pandas to 1e-9
DE       599894   27.669   26.203   True
ES       398877   30.599   28.985   True
FR       501688   33.687   31.852   True
IT       299960   37.400   35.296   True
PT       199581   41.324   39.189   True
largest batch held: 1.41 MB; the same two columns whole: 28.0 MB
```

The streamed means and standard deviations agree with pandas to within 1e-9 (the last digits depend on the order in which batches arrive), while memory held at any moment is one 100,000-row batch (about 1.4 MB) instead of 28 MB for the same two columns. The cost is a pass over the data and an aggregate that decomposes; the median of `amount` would not be available this way.

### Step 3: read less by pruning partitions

```python
cutoff = datetime.date(2024, 1, 7)
flt = ds.field("event_date") >= cutoff
all_frags = list(dataset.get_fragments())
kept = list(dataset.get_fragments(filter=flt))
print(f"files in dataset: {len(all_frags)}; files that can contain event_date >= {cutoff}: {len(kept)}")
n_rows = dataset.scanner(columns=["amount"], filter=flt).count_rows()
print("rows returned:", n_rows, " check against pandas:", int((full["event_date"] >= cutoff).sum()))
```

Expected output:

```text
files in dataset: 8; files that can contain event_date >= 2024-01-07: 2
rows returned: 500415  check against pandas: 500415
```

The filter is answered from folder names alone: six of the eight files are never opened. Partition on a column that queries filter on and that has few distinct values (a date, a country); partitioning on `user_id` would create 200,000 tiny files and spend its time on file overhead. A common guideline is to aim for files of tens to hundreds of megabytes; our files are small only because the demo is.

### Step 4: a miniature MapReduce

Spark and MapReduce add one thing to the picture: when the key space is large, partial results must be routed to the worker that owns each key. We simulate map, optional combine, shuffle and reduce in one process, to count what moves.

```python
from bigdata_tools import mini_mapreduce

records = list(zip(full["country"].to_numpy()[:400_000], full["amount"].to_numpy()[:400_000]))

def map_fn(rec):
    country, amount = rec
    yield country, (1, float(amount))                    # (count, sum): a decomposable summary

def reduce_fn(values):
    return (sum(v[0] for v in values), sum(v[1] for v in values))

plain, st_plain = mini_mapreduce(records, n_mappers=8, n_reducers=4, map_fn=map_fn, reduce_fn=reduce_fn)
combined, st_comb = mini_mapreduce(records, 8, 4, map_fn, reduce_fn, combine=True)

truth = full.iloc[:400_000].groupby("country")["amount"].agg(["count", "sum"])
print("same answer as pandas:", all(plain[c][0] == truth.loc[c, "count"] and
                                    np.isclose(plain[c][1], truth.loc[c, "sum"]) for c in plain))
print("combiner changes the answer:", combined.keys() != plain.keys() or any(
    not np.isclose(combined[c][1], plain[c][1]) for c in plain))
print(f"pairs emitted by mappers: {st_plain.emitted}")
print(f"pairs shuffled without combiner: {st_plain.shuffled}   with combiner: {st_comb.shuffled}")
print("pairs reaching each of 4 reducers, no combiner:", st_plain.reducer_loads)
```

Expected output:

```text
same answer as pandas: True
combiner changes the answer: False
pairs emitted by mappers: 400000
pairs shuffled without combiner: 400000   with combiner: 40
pairs reaching each of 4 reducers, no combiner: [100294, 199590, 100116, 0]
```

The combiner leaves the answer unchanged and cuts the shuffle from 400,000 pairs to 40 (8 mappers × 5 countries). This is only legal because the reduce function is associative and commutative; a reducer that computed an *average* of averages would give a wrong answer, since it would weight each mapper equally regardless of how many records it saw. The last line shows skew in miniature: five keys hashed onto four reducers leave one reducer idle and give another the traffic of two countries. With few, unevenly heavy keys, adding reducers does not help.

## Use it

### DuckDB: SQL over files

DuckDB reads Parquet directly, pushes projections and filters into the scan, and runs the query vectorised and multithreaded. Our pruning counts reappear in the query plan.

```python
import re
import duckdb

con = duckdb.connect()
con.execute("SET threads = 1")  # one thread: float sums are then added in a fixed order
src = f"read_parquet('{work}/events/**/*.parquet', hive_partitioning = true)"
query = f"""
    SELECT country, count(*) AS n, avg(amount) AS mean_amount, stddev_samp(amount) AS std_amount
    FROM {src}
    WHERE event_date >= DATE '2024-01-07'
    GROUP BY country ORDER BY country
"""
duck = con.sql(query).df()
sub = full[full["event_date"] >= cutoff].groupby("country")["amount"].agg(["count", "mean", "std"]).reset_index()
print(duck.round(3).to_string(index=False))
print("matches pandas:", np.allclose(duck[["n", "mean_amount", "std_amount"]].to_numpy(float),
                                     sub[["count", "mean", "std"]].to_numpy(float)))

plan = con.sql("EXPLAIN " + query).fetchall()[0][1]
print("files scanned:", re.search(r"Scanning Files: (\d+/\d+)", plan).group(1))
print("columns read :", re.search(r"Projections: ([^\n│]+)", plan.split("READ_PARQUET")[1]).group(1).strip())
```

Expected output:

```text
country      n  mean_amount  std_amount
     DE 150360       27.630      26.187
     ES  99402       30.607      29.045
     FR 125455       33.815      31.870
     IT  75076       37.278      34.928
     PT  50122       41.363      39.466
matches pandas: True
files scanned: 2/8
columns read : country, amount
```

DuckDB agrees with pandas, reads two of the eight files and only the columns `country` and `amount`, with no code from us. (DuckDB normally runs on all cores. Parallel sums of floats are not bit-for-bit reproducible, because the partial sums are added in a different order from run to run; we pinned one thread so that the printed output is stable. Sum DECIMALs or round when you need stable output on many threads.) (The wording of query plans differs between DuckDB versions; the regular expressions here were written against the installed one.)

Joins and window functions work as in any SQL database ([1.8](../../01-cs-foundations/08-sql-and-databases/README.md)), and pandas DataFrames can be queried by name:

```python
regions = pd.DataFrame({"country": ["DE", "ES", "FR", "IT", "PT"],
                        "region": ["Central", "Iberia", "West", "South", "Iberia"]})
by_region = con.sql(f"""
    SELECT r.region, sum(e.amount::DECIMAL(18, 2)) AS revenue,  -- exact decimal sum
           rank() OVER (ORDER BY sum(e.amount::DECIMAL(18, 2)) DESC) AS revenue_rank
    FROM {src} e JOIN regions r USING (country)
    GROUP BY r.region ORDER BY revenue_rank
""").df()
ref_region = full.merge(regions, on="country").groupby("region")["amount"].sum().sort_values(ascending=False)
print(by_region.round(1).to_string(index=False))
print("matches pandas:", np.allclose(by_region["revenue"], ref_region.to_numpy()),
      list(by_region["region"]) == list(ref_region.index))
```

Expected output:

```text
 region    revenue  revenue_rank
 Iberia 20452597.4             1
   West 16900505.0             2
Central 16598335.4             3
  South 11218436.0             4
matches pandas: True True
```

DuckDB can spill intermediate results to a temporary directory when a query needs more memory than its limit. We sort two million rows under a 100 MB limit, less than the 168 MB the pandas copy occupies:

```python
con2 = duckdb.connect()
con2.execute("SET memory_limit = '100MB'")
con2.execute("SET threads = 1")  # fewer threads, fewer buffers held at once
con2.execute(f"SET temp_directory = '{work}/spill'")
check = f"""SELECT max(rn), sum(length(status)), round(sum(amount), 2)
            FROM (SELECT *, row_number() OVER (ORDER BY latency_ms, user_id, amount) AS rn FROM {src})"""
rn_max, status_chars, total = con2.execute(check).fetchone()
print("under a 100 MB limit:", rn_max, status_chars, total)
print("in memory (pandas)   :", len(full), int(full["status"].str.len().sum()), round(float(full["amount"].sum()), 2))

con3 = duckdb.connect()
con3.execute("SET memory_limit = '30MB'")
con3.execute("SET threads = 1")
try:
    con3.execute(check).fetchone()
    print("30 MB: ok")
except duckdb.OutOfMemoryException:
    print("30 MB: out of memory error")
```

Expected output:

```text
under a 100 MB limit: 2000000 4181152 65169873.73
in memory (pandas)   : 2000000 4181152 65169873.73
30 MB: out of memory error
```

The query completes under the 100 MB limit with the same answer as the in-memory one. A limit of 30 MB is too small for it, so a limit is not a guarantee: a query whose working buffers cannot be spilled, or that has too little memory even to hold them in pieces, still fails.

### Spark: the same idea across machines

Spark is not installed with this book (it needs a Java runtime and is worth running only on a cluster or in a managed notebook), so this block is shown but not run. It is the group-by of Step 2, written for a cluster:

```python
# no-run
# pip install pyspark          (optional; needs Java)
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("events").getOrCreate()
events = spark.read.parquet("s3://my-bucket/events/")             # lazy: nothing is read yet

result = (events
          .where(F.col("event_date") >= "2024-01-07")             # narrow: filter, pushed to the scan
          .groupBy("country")                                     # wide: needs a shuffle by country
          .agg(F.count("*").alias("n"), F.avg("amount").alias("mean_amount"),
               F.stddev("amount").alias("std_amount")))

result.explain()          # prints the physical plan: scan, partial aggregate, Exchange (shuffle), final aggregate
result.write.mode("overwrite").parquet("s3://my-bucket/summary/")   # the action that runs the job

# joining a large table to a small one: broadcast the small side so the large one is not shuffled
big_with_region = events.join(F.broadcast(spark.read.parquet("s3://my-bucket/regions/")), "country")
```

Notice the correspondences with this chapter. `where` before `groupBy` becomes partition pruning and predicate pushdown. The plan's partial aggregate, `Exchange hashpartitioning(country)`, final aggregate is exactly our combiner, shuffle and reduce. The number of partitions after a shuffle is a setting (200 by default in Spark SQL), and a skewed key shows up as one straggler task. As of Spark 3.x, adaptive query execution adjusts some of these choices at run time ([Spark documentation](#references)).

### Which tool when

| Situation | Reach for |
| --- | --- |
| Fits in memory, interactive exploration | pandas |
| Larger than memory, or many files, on one machine | DuckDB (or another columnar engine) with Parquet |
| Many terabytes, data already on a cluster, or shared teams | Spark or a cloud warehouse |
| Streaming aggregates over a stream you cannot revisit | a decomposable summary per window ([15.10 Stream processing](../../15-system-design/10-stream-processing/README.md)) |

## Common mistakes

- **Averaging averages.** The mean of per-batch means is wrong when batches differ in size. Carry (count, sum), or (count, mean, M2), and divide at the end.
- **Computing variance as Σx² − (Σx)²/n.** With large values and a small spread this subtracts two nearly equal numbers and can even go negative. Use the merge formula above.
- **Partitioning on a high-cardinality column.** Millions of tiny files make every query slower. Partition on dates or low-cardinality categories, and keep files from getting tiny.
- **Pulling everything into pandas after a SQL filter that did not filter.** A filter on a computed expression (`WHERE year(ts) = 2024`) may defeat pruning, whereas `ts >= '2024-01-01' AND ts < '2025-01-01'` can use statistics. Check the plan.
- **Reaching for a cluster first.** A shuffle moves data over a network, orders of magnitude slower than memory. Try a single machine with columnar files before distributing.

## Summary

- "Big" means "the obvious approach fails": pull three levers, read less, process in pieces, or use more machines.
- Decomposable aggregates (count, sum, min, max, mean via sum and count, variance via count, mean and M2) can be computed from merged partial summaries in any order; median and exact distinct counts cannot.
- Columnar files plus projection pushdown, partition pruning and row-group statistics let an engine skip most of the data; vectorised execution makes the rest fast.
- A distributed group-by or join needs a shuffle by key; a combiner (partial aggregation) shrinks it, broadcasting a small table avoids it, and skew makes one task the bottleneck.
- DuckDB gives you a columnar, vectorised, out-of-core SQL engine in-process; Spark gives the same plans across machines.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md). Next, the quality of the data itself: [5.9 Data quality and labeling](../09-data-quality-and-labeling/README.md).

## References

- Dean, J., Ghemawat, S. (2004). MapReduce: simplified data processing on large clusters. *OSDI 2004*. https://research.google/pubs/mapreduce-simplified-data-processing-on-large-clusters/
- Zaharia, M., et al. (2012). Resilient distributed datasets: a fault-tolerant abstraction for in-memory cluster computing. *NSDI 2012*. https://www.usenix.org/conference/nsdi12/technical-sessions/presentation/zaharia
- Armbrust, M., et al. (2015). Spark SQL: relational data processing in Spark. *SIGMOD 2015*, 1383-1394. https://doi.org/10.1145/2723372.2742797
- Boncz, P. A., Zukowski, M., Nes, N. (2005). MonetDB/X100: hyper-pipelining query execution. *CIDR 2005*. https://www.cidrdb.org/cidr2005/papers/P19.pdf
- Raasveldt, M., Mühleisen, H. (2019). DuckDB: an embeddable analytical database. *SIGMOD 2019*, 1981-1984. https://doi.org/10.1145/3299869.3320212
- Chan, T. F., Golub, G. H., LeVeque, R. J. (1979). Updating formulae and a pairwise algorithm for computing sample variances. Technical report STAN-CS-79-773, Stanford University.
- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapter 10 (batch processing).
- Apache Spark documentation: SQL performance tuning (adaptive query execution, broadcast joins). https://spark.apache.org/docs/latest/sql-performance-tuning.html
- DuckDB documentation: Parquet, hive partitioning and out-of-memory processing. https://duckdb.org/docs/
