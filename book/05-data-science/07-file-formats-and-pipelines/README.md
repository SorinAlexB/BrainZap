# 5.7 File formats and data pipelines

> Track: **Deep** · Time: ~75 min · Prerequisites: [5.1 pandas essentials](../01-pandas-essentials/README.md), [1.6 How computers work](../../01-cs-foundations/06-how-computers-work/README.md). Helpful: [1.4 Graphs, BFS, DFS](../../01-cs-foundations/04-graphs-and-search/README.md) (topological order)
>
> You will be able to: explain why a columnar file such as Parquet is smaller and faster to query than CSV or JSON, measure the difference, use column pruning, row-group statistics and partitioning to read less data, and build a small pipeline whose steps run in dependency order, write atomically, and skip work that is already done.

**Origin.** CSV was in use for decades before RFC 4180 documented a common form of it ([Shafranovich 2005](#references)). JSON was popularized by Douglas Crockford in the early 2000s and is now specified by RFC 8259 ([Bray 2017](#references)). Apache Parquet was started by Twitter and Cloudera in 2013, with a nested column layout taken from Google's Dremel ([Melnik et al. 2010](#references)); Apache Arrow, the in-memory columnar format that pandas and DuckDB use to read it, followed in 2016.

## Why this matters

A dataset of 100 million events is about 4.5 GB as CSV (at the 45 bytes per row of the table below). Reading it to compute one average means parsing every byte of every column, as text, every time. The same data in Parquet is a third to a half of the size, keeps its types, and lets a query that needs two columns and one week read just those two columns of that week. That is the difference between a feature pipeline that runs in two minutes and one that runs in an hour, and between a training job that gets the right zip codes and one that silently turned "0042" into 42. The pipeline half of this chapter covers what happens when such steps run every night: in the right order, without half-written files, and without recomputing what has not changed.

## Intuition

A table is two-dimensional, but a file is a one-dimensional sequence of bytes. Something has to decide the order.

```mermaid
flowchart TB
    subgraph R[Row-oriented: CSV, JSON lines]
        r1["ts1, user1, PT, view, ...  |  ts2, user2, ES, click, ...  |  ts3, ..."]
    end
    subgraph C[Column-oriented: Parquet]
        c1["ts1, ts2, ts3, ... | user1, user2, user3, ... | PT, ES, PT, ... | view, click, ..."]
    end
```

A **row-oriented** file stores one record after another. That suits writing one event at a time and reading whole records. A **column-oriented** file stores all values of one column together. That suits analytics, which typically reads a few columns of many rows, for two reasons:

1. **You read only the columns you need.** An average of `value` touches one column out of six.
2. **A column compresses well.** Its values have one type and often repeat: a `country` column of five distinct strings can be stored as small integer codes, and if the rows are sorted by country, as five runs.

Kleppmann's *Designing Data-Intensive Applications* explains both points in its section on column-oriented storage ([Kleppmann 2017](#references), chapter 3).

## The idea, precisely

**What each format stores.**

| | CSV | JSON (lines) | Parquet |
| --- | --- | --- | --- |
| Layout | rows of text | rows of text, keys repeated in every row | columns, binary, in row groups |
| Types | none: every value is text | string, number, boolean, null, array, object; no dates; numbers are often read as 64-bit floats | full schema: integer widths, floats, strings, booleans, timestamps with unit, decimals, nested types |
| Schema | header row at best | implied by each record | stored in the file footer |
| Read a subset of columns | parse everything | parse everything | read only those columns |
| Compression | whole-file (gzip), then no random access | whole-file | per column chunk: encodings plus a codec (Snappy, Zstandard, gzip) |
| Human-readable | yes | yes | no |

**Parquet's structure.** A file is split into **row groups** (horizontal slices, typically tens of thousands to millions of rows). Within a row group, each column is a **column chunk**, itself split into pages. The **footer** at the end of the file holds the schema and, for every column chunk, its location, size and **statistics**: minimum, maximum, and null count. A reader first reads the footer, then fetches only what it needs ([Apache Parquet documentation](#references)).

**Encodings.** Before general compression, Parquet encodes values with schemes that exploit the structure of a single column:

- **Dictionary encoding**: store the distinct values once and replace each value by its index. With k distinct values, an index needs ⌈log₂ k⌉ bits. Five countries need 3 bits per row instead of a 2-byte string plus a separator.
- **Run-length encoding (RLE)**: store a run of r equal consecutive values as (value, r). Its benefit depends entirely on sort order: random order gives runs of length about 1, sorted order gives one run per distinct value.
- **Bit packing**: store small integers in the minimum number of bits.

Then a codec such as Snappy (fast, moderate ratio) or Zstandard (slower to write, smaller) compresses each page.

**Reading less.** Three mechanisms let a query skip data:

1. **Column pruning (projection)**: read only the requested columns.
2. **Predicate pushdown**: for a filter like `ts between t₁ and t₂`, skip every row group whose [min, max] for `ts` does not overlap [t₁, t₂]. It works well only if the data is sorted or clustered by the filter column; on random order every row group spans the whole range.
3. **Partitioning**: split a dataset into folders by a column's value, such as `country=PT/`, `country=ES/` (the "Hive-style" layout). A filter on that column skips whole folders without opening them.

**Pipelines.** A data pipeline is a set of steps, each reading some datasets and writing others. Dependencies form a directed acyclic graph (DAG), and a valid execution order is a **topological order**: every step after all of its inputs. Three properties make a pipeline safe to rerun every night:

- **Atomic outputs.** Write to a temporary file, then rename it into place. A crash leaves the old output, never half of a new one. On POSIX, `os.replace` within one file system is atomic; on Windows it is usually, but not guaranteed to be.
- **Idempotence.** Running a step twice on the same inputs produces the same output, so retries are harmless. Avoid "append to the output" steps without a key to deduplicate on.
- **Incrementality.** Skip a step whose inputs have not changed, detected by content hashes (as `make` does with timestamps, and tools such as DVC do with hashes, [14.2](../../14-ml-production/02-data-and-model-versioning/README.md)).

Each step boundary is also where to validate data before passing it on ([5.9 Data quality and labeling](../09-data-quality-and-labeling/README.md)). Orchestrators such as Airflow, Dagster and Prefect add scheduling, retries and monitoring on top of exactly this model ([Lakshmanan et al. 2020](#references), "Workflow Pipeline").

## Build it

The helpers live in [`src/file_formats.py`](src/file_formats.py). All files are written to a temporary folder that is deleted at the end.

### Step 1: an event log with awkward types

```python
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from file_formats import make_events

events = make_events(200_000)
tmp = tempfile.TemporaryDirectory()
work = Path(tmp.name)
print(events.shape)
print(events.dtypes.astype(str).to_dict())
print(events.head(3).to_string())
```

Expected output:

```text
(200000, 6)
{'ts': 'datetime64[us]', 'user_id': 'int64', 'country': 'str', 'event': 'str', 'zip': 'str', 'value': 'float64'}
                   ts  user_id country  event   zip  value
0 2024-01-01 00:00:09    13429      PT  click  6515  29.14
1 2024-01-01 00:00:09    11472      PT   view  2278  10.17
2 2024-01-01 00:00:28     3558      PT   view  2720   1.13
```

Note the zip code: text with leading zeros, because "0042" is a code, not the number 42.

### Step 2: encode one column by hand

```python
from file_formats import bits_needed, dictionary_encode, run_length_encode

country = events["country"].tolist()
dictionary, codes = dictionary_encode(country)
raw_bytes = sum(len(c) + 1 for c in country)                # as in a CSV: the text plus a separator
dict_bytes = len(codes) * bits_needed(len(dictionary)) / 8
print(f"dictionary {dictionary}, {bits_needed(len(dictionary))} bits per value")
print(f"raw text {raw_bytes:,} bytes -> dictionary codes {dict_bytes:,.0f} bytes")

runs_time_order = run_length_encode(codes)
runs_sorted = run_length_encode(sorted(codes))
print(f"RLE runs in time order: {len(runs_time_order):,};  sorted by country: {len(runs_sorted)}")
```

Expected output:

```text
dictionary ['PT', 'IT', 'DE', 'ES', 'FR'], 3 bits per value
raw text 600,000 bytes -> dictionary codes 75,000 bytes
RLE runs in time order: 147,416;  sorted by country: 5
```

Dictionary encoding alone shrinks the column 8-fold. Run-length encoding is useless in time order (runs average 1.4 values) and spectacular after sorting by country (five runs for 200,000 values). This is why the sort order you write a Parquet file in changes its size, and why tables are often sorted by low-cardinality columns that queries filter on.

### Step 3: the same table in five formats

```python
import gzip
import os

paths = {
    "csv": work / "events.csv",
    "csv.gz": work / "events.csv.gz",
    "jsonl": work / "events.jsonl",
    "parquet (snappy)": work / "events_snappy.parquet",
    "parquet (zstd)": work / "events_zstd.parquet",
}
events.to_csv(paths["csv"], index=False)
paths["csv.gz"].write_bytes(gzip.compress(paths["csv"].read_bytes(), mtime=0))
events.to_json(paths["jsonl"], orient="records", lines=True, date_format="iso")
events.to_parquet(paths["parquet (snappy)"], compression="snappy", row_group_size=20_000)
events.to_parquet(paths["parquet (zstd)"], compression="zstd", row_group_size=20_000)

csv_size = os.path.getsize(paths["csv"])
for name, p in paths.items():
    size = os.path.getsize(p)
    print(f"{name:17s} {size / 1e6:6.2f} MB  ({size / csv_size:4.0%} of CSV)")
```

Expected output:

```text
csv                 8.95 MB  (100% of CSV)
csv.gz              2.52 MB  ( 28% of CSV)
jsonl              21.15 MB  (236% of CSV)
parquet (snappy)    3.95 MB  ( 44% of CSV)
parquet (zstd)      2.98 MB  ( 33% of CSV)
```

These sizes are for pyarrow 26 and pandas 3.1; other versions differ by a few percent. JSON lines is the largest: it repeats every key name in every row. Parquet with Zstandard is a third of the CSV, a little larger than the gzipped CSV, but unlike the gzip file it keeps its types and can be read column by column without decompressing the rest. The table is mostly random numbers (user ids, zip codes, values), which no format compresses much; real logs, with repeated values and sorted keys, usually compress better.

### Step 4: what survives the round trip

```python
back_csv = pd.read_csv(paths["csv"])
back_json = pd.read_json(paths["jsonl"], lines=True)
back_pq = pd.read_parquet(paths["parquet (zstd)"])
for name, back in [("csv", back_csv), ("jsonl", back_json), ("parquet", back_pq)]:
    print(f"{name:8s} ts: {str(back['ts'].dtype):15s} zip: {str(back['zip'].dtype):6s} first zips {back['zip'].head(3).tolist()}")
print("parquet identical:", back_pq.equals(events))
```

Expected output:

```text
csv      ts: str             zip: int64  first zips [6515, 2278, 2720]
jsonl    ts: str             zip: int64  first zips [6515, 2278, 2720]
parquet  ts: datetime64[us]  zip: str    first zips ['6515', '2278', '2720']
parquet identical: True
```

CSV returned the timestamps as text and the zip codes as integers, so any zip code with leading zeros is now wrong (it happens to be invisible in these first three rows; 10% of all zip codes start with 0). JSON has no date type, so the timestamps came back as strings; the zip codes were stored as quoted strings, but `pd.read_json` converts number-like strings to numbers by default, so they were damaged too. Parquet returned exactly the DataFrame we wrote, dtypes included: `datetime64[us]`, `int64`, and the pandas 3 `str` dtype. With CSV, pass `dtype={"zip": str}` and `parse_dates=["ts"]` every time you read; with Parquet the schema travels with the data.

### Step 5: read less with statistics

```python
import pyarrow.parquet as pq
from file_formats import row_groups_to_read

meta = pq.ParquetFile(paths["parquet (zstd)"]).metadata
print(f"{meta.num_rows:,} rows in {meta.num_row_groups} row groups")
stats = meta.row_group(0).column(meta.schema.names.index("ts")).statistics
print(f"row group 0: ts from {stats.min} to {stats.max}")

lo, hi = pd.Timestamp("2024-01-10"), pd.Timestamp("2024-01-12")
keep = row_groups_to_read(meta, "ts", lo, hi)
print(f"row groups overlapping {lo.date()}..{hi.date()}: {keep}")

shuffled = events.sample(frac=1, random_state=0)
shuffled.to_parquet(work / "shuffled.parquet", row_group_size=20_000)
meta_s = pq.ParquetFile(work / "shuffled.parquet").metadata
print(f"same query on shuffled rows: {len(row_groups_to_read(meta_s, 'ts', lo, hi))} of {meta_s.num_row_groups} row groups")
```

Expected output:

```text
200,000 rows in 10 row groups
row group 0: ts from 2024-01-01 00:00:09 to 2024-01-04 01:43:47
row groups overlapping 2024-01-10..2024-01-12: [2, 3]
same query on shuffled rows: 10 of 10 row groups
```

Because the log is sorted by time, a two-day query needs two row groups out of ten; the other eight are never read. After shuffling the rows, every row group contains every day, so the statistics rule nothing out.

### Step 6: a pipeline that runs in order and skips finished work

Three steps: parse the raw CSV into Parquet, aggregate daily revenue, and summarize by country. We run the pipeline twice, then change the raw data and run it again.

```python
from file_formats import Task, atomic_write_bytes, run_pipeline, topological_order


def parse(inputs, output):
    df = pd.read_csv(inputs[0], dtype={"zip": str}, parse_dates=["ts"])
    df.to_parquet(output)                       # pandas writes directly; see the note below


def daily(inputs, output):
    df = pd.read_parquet(inputs[0])
    out = df[df["event"] == "purchase"].groupby(df["ts"].dt.date)["value"].sum().rename("revenue")
    atomic_write_bytes(output, out.to_frame().to_csv().encode())


def by_country(inputs, output):
    df = pd.read_parquet(inputs[0])
    out = df.groupby("country")["value"].agg(["count", "sum"]).round(2)
    atomic_write_bytes(output, out.to_csv().encode())


pipe_dir = work / "pipeline"
pipe_dir.mkdir()
events.head(20_000).to_csv(pipe_dir / "raw.csv", index=False)
tasks = {
    "parse": Task("parse", ["raw.csv"], "clean.parquet", parse),
    "daily": Task("daily", ["clean.parquet"], "daily.csv", daily, deps=["parse"]),
    "by_country": Task("by_country", ["clean.parquet"], "by_country.csv", by_country, deps=["parse"]),
}
print("order:", topological_order(tasks))
print("run 1 ran:", run_pipeline(tasks, pipe_dir))
print("run 2 ran:", run_pipeline(tasks, pipe_dir))
events.head(25_000).to_csv(pipe_dir / "raw.csv", index=False)       # new data arrived
print("run 3 ran:", run_pipeline(tasks, pipe_dir))
print((pipe_dir / "by_country.csv").read_text())
```

Expected output:

```text
order: ['parse', 'by_country', 'daily']
run 1 ran: ['parse', 'by_country', 'daily']
run 2 ran: []
run 3 ran: ['parse', 'by_country', 'daily']
country,count,sum
DE,2652,53357.47
ES,6226,124970.19
FR,3705,72542.62
IT,2476,51183.23
PT,9941,199936.84

```

The second run did nothing because every input hash matched. After the raw file changed, `parse` ran, its output changed, and both downstream steps ran too. A real orchestrator adds a scheduler, retries and logs, but the core is these few lines: a topological order, content hashes, and atomic writes. (`to_parquet` above writes in place; for full safety, write to a temporary path in the same folder and `os.replace` it, as `atomic_write_bytes` does.)

## Use it

**Topological sort from the standard library.**

```python
from graphlib import TopologicalSorter

ts = TopologicalSorter({name: set(t.deps) for name, t in tasks.items()})
print(list(ts.static_order()))
```

Expected output:

```text
['parse', 'daily', 'by_country']
```

Any order with `parse` first is valid; ours breaks ties alphabetically.

**Column pruning and pushdown with pyarrow.**

```python
import pyarrow.dataset as ds

table = pq.read_table(paths["parquet (zstd)"], columns=["ts", "value"],
                      filters=[("ts", ">=", lo), ("ts", "<", hi)])
print(table.num_rows, table.column_names)
expected = events[(events["ts"] >= lo) & (events["ts"] < hi)]
print(table.num_rows == len(expected), np.isclose(table["value"].to_numpy().sum(), expected["value"].sum()))
```

Expected output:

```text
12715 ['ts', 'value']
True True
```

**Hive-style partitioning.**

```python
ds.write_dataset(pq.read_table(paths["parquet (zstd)"]), work / "by_country", format="parquet",
                 partitioning=["country"], partitioning_flavor="hive")
print(sorted(p.name for p in (work / "by_country").iterdir()))
pt = ds.dataset(work / "by_country", format="parquet", partitioning="hive")
pt_rows = pt.to_table(filter=ds.field("country") == "PT").num_rows
print(pt_rows, pt_rows == int((events["country"] == "PT").sum()))
tmp.cleanup()
```

Expected output:

```text
['country=DE', 'country=ES', 'country=FR', 'country=IT', 'country=PT']
79765 True
```

The `PT` query opens one folder of five. Partition on columns that queries filter on and that have few distinct values; partitioning on `user_id` would create 20,000 tiny files, and per-file overhead would dominate.

When to use what: CSV for small files people open in a spreadsheet and for exchange with systems that know nothing else; JSON for nested, irregular records and APIs; Parquet for anything analytical you will read more than once. For row-at-a-time streaming between services, binary row formats with schemas (Avro, Protocol Buffers) are common; [15.4 Encoding and schema evolution](../../15-system-design/04-encoding-and-evolution/README.md) covers how they handle changing schemas.

## Common mistakes

- **Trusting CSV types.** Leading zeros, long IDs (integers above 2⁵³ lose precision once parsed as floats, as many JSON parsers do), dates, and missing values all change on a CSV round trip. Pass `dtype=` and `parse_dates=` explicitly, or use Parquet.
- **Partitioning on high-cardinality columns.** Thousands of tiny files are slower than one large one. Aim for files of roughly 100 MB to 1 GB and partition only on low-cardinality filter columns.
- **Writing outputs in place.** A crash mid-write leaves a truncated file that the next step reads happily. Write to a temporary name and rename.
- **Non-idempotent steps.** "Append today's rows" run twice duplicates a day. Overwrite a partition for the day instead, or deduplicate on a key.
- **Expecting statistics to help on unsorted data.** Row-group min/max skipping only works when the filter column is sorted or clustered.

## Summary

- Row formats (CSV, JSON) suit record-at-a-time exchange; columnar Parquet suits analytics: smaller, typed, and readable column by column.
- Columns compress through dictionary encoding, run-length encoding (which depends on sort order), and a codec such as Snappy or Zstandard.
- Parquet's footer stores the schema and per-row-group min/max statistics, enabling column pruning and predicate pushdown; partition folders skip whole files.
- A pipeline is a DAG run in topological order; make each step atomic (temp file plus rename), idempotent, and skippable when its input hashes are unchanged.
- Validate data at step boundaries, and write the order and types down in the files, not in people's heads.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapter 3, "Storage and Retrieval" (column-oriented storage, column compression, sort order); chapter 4, "Encoding and Evolution"; chapter 10, "Batch Processing".
- Melnik, S., Gubarev, A., Long, J. J., Romer, G., Shivakumar, S., Tolton, M., Vassilakis, T. (2010). Dremel: interactive analysis of web-scale datasets. *Proceedings of the VLDB Endowment*, 3(1–2), 330–339. https://doi.org/10.14778/1920841.1920886
- Apache Parquet documentation: file format, encodings. https://parquet.apache.org/docs/
- Shafranovich, Y. (2005). Common format and MIME type for comma-separated values (CSV) files. RFC 4180. https://www.rfc-editor.org/rfc/rfc4180
- Bray, T., ed. (2017). The JavaScript Object Notation (JSON) data interchange format. RFC 8259. https://www.rfc-editor.org/rfc/rfc8259
- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. Chapter 6, "Workflow Pipeline" and "Feature Store".
- Apache Arrow documentation: Reading and writing Parquet files; Tabular datasets. https://arrow.apache.org/docs/python/
