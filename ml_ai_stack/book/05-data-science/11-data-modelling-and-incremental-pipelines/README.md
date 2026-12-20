# 5.11 Data modelling and incremental pipelines

> Track: **Deep** · Time: ~80 min · Prerequisites: [5.7 File formats and pipelines](../07-file-formats-and-pipelines/README.md), [1.8 SQL and relational databases](../../01-cs-foundations/08-sql-and-databases/README.md), [5.9 Data quality and labeling](../09-data-quality-and-labeling/README.md)
>
> You will be able to: make a load idempotent with MERGE instead of append, keep the history of a changing dimension as a type-2 slowly changing dimension and join facts to the version valid at the time, load incrementally with a high-water mark without losing late-arriving rows, backfill a date range safely by overwriting partitions, write a data contract and check whether a schema change breaks its consumers, and implement table snapshots with atomic commits, time travel and copy-on-write deletes, the mechanism behind Delta Lake and Apache Iceberg.

**Origin.** Dimensional modelling and slowly changing dimensions are Ralph Kimball's ([Kimball and Ross 2013](#references)); the `MERGE` statement entered the SQL standard in SQL:2003. Incremental processing with watermarks comes from stream processing ([Akidau et al. 2015](#references)); partition-overwrite and "functional data engineering" (pipelines as pure functions of immutable partitions, so any day can be recomputed) were popularised by [Beauchemin 2018](#references). Data contracts follow schema-compatibility rules from Avro and Protobuf schema registries, and log-structured table formats are Delta Lake ([Armbrust et al. 2020](#references)) and Apache Iceberg. [Reis and Housley 2022](#references) survey the field; this chapter builds each mechanism in pandas and checks it against a full recomputation.

## Why this matters

Every model is trained on tables someone built, and most data bugs that reach a model are pipeline bugs: a job rerun after a failure that doubled a day's rows, a customer's current plan used to label last year's orders, rows that arrived late and were never loaded, a renamed column that silently turned a feature into nulls, or a bad write that nobody could undo. These are not exotic failures; they happen in every data team, and each has a standard, simple fix. Knowing them is what separates a pipeline that can be rerun at 3 a.m. without fear from one that cannot.

## Intuition

Treat tables as the output of functions over immutable inputs, so any piece can be rebuilt; make every write safe to repeat; keep history instead of overwriting it, so the past can be reconstructed; and make every change to a table's shape explicit and checked.

```mermaid
flowchart LR
  src([Operational database<br/>and event log]):::client --> extract[Extract new or<br/>changed rows]:::service
  extract -->|"watermark on event time"| lost[Late rows never loaded]:::risk
  extract -->|"watermark on arrival time,<br/>or a lookback window"| load{"How to write?"}
  load -->|"append"| dup[Rerun doubles rows]:::risk
  load -->|"MERGE by key /<br/>overwrite partition"| table[(Warehouse table)]:::data
  src --> dim[Dimension changes]:::service
  dim -->|"overwrite in place"| wrong[History lost: facts joined<br/>to today's values]:::risk
  dim -->|"type 2: close old row,<br/>open new version"| hist[(History table)]:::data
  hist -->|"as-of join"| table
  table --> contract{"Contract check"}
  contract -->|"breaking change"| block[Block the release]:::risk
  contract -->|"passes"| snap[(Snapshot log:<br/>versions, time travel)]:::data
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Each red box is a classic pipeline bug; each fix is a rule about how rows are selected, written, versioned or checked.

## The idea, precisely

**Idempotence.** A load $f$ is idempotent if $f(f(T, B), B) = f(T, B)$: running it again with the same batch changes nothing. Append is not; MERGE on a key (update matching rows, insert new ones) and overwriting a whole partition are.

**Type-2 slowly changing dimension.** Each version of an entity is a row with `valid_from`, `valid_to` and `is_current`. When a tracked attribute changes on day $d$, the current row gets `valid_to = d` and a new row opens with `valid_from = d`. A fact at time $t$ joins the version with $\text{valid\_from} \le t < \text{valid\_to}$ (an *as-of* join).

**Incremental loads.** Each run selects rows with a watermark column above the previous run's high-water mark. If the watermark is the *event* time and rows can arrive late, rows whose event time is already below the mark are skipped forever. Use the *arrival* (ingestion) time as the watermark, or reprocess a lookback window of $L$ days and MERGE, which is safe because MERGE is idempotent.

**Backfills.** If each daily partition is a pure function of that day's inputs, a backfill is "recompute partitions $d_1..d_2$ and overwrite them": rerunnable, parallel, and independent of the rest of the table.

**Data contracts.** A contract states columns, types, nullability, allowed values and keys. A schema change is backward compatible for existing consumers if it only adds nullable columns; removing or renaming a column, changing its type, making it nullable or adding unexpected values breaks them.

**Snapshot tables.** Data lives in immutable files; a version is the list of files that make up the table. A write adds new files and commits a new version atomically, failing if another writer committed first (optimistic concurrency). Readers choose a version (time travel); a delete rewrites only the affected files (copy-on-write).

## Build it

The code is in [`src/data_modelling.py`](src/data_modelling.py). The source system is simulated: 30 days of a `customers` table whose rows change (plan upgrades and downgrades, moves, sign-ups) and an `orders` log in which about one order in ten reaches the warehouse one to three days after it happened.

### Step 1: reruns, append and MERGE

```python
import pandas as pd
from data_modelling import *

snapshots, orders = simulate_source()
print(f"{len(orders)} orders over 30 days; {(orders.arrival_day > orders.event_day).mean():.1%} arrive late")
print(orders.head(3).to_string(index=False))
day5 = orders[orders.event_day == 5]
appended = naive_append(naive_append(pd.DataFrame(columns=orders.columns), day5), day5)
merged = merge_upsert(merge_upsert(pd.DataFrame(columns=orders.columns), day5, "order_id"), day5, "order_id")
print(f"day 5 has {len(day5)} orders; after loading it twice: append {len(appended)} rows, MERGE {len(merged)} rows")
```

Expected output:

```text
825 orders over 30 days; 9.5% arrive late
order_id  customer_id  amount  event_day  arrival_day
    o0-0           86     9.0          0            0
    o0-1          164    10.3          0            0
    o0-2          132     9.6          0            0
day 5 has 24 orders; after loading it twice: append 48 rows, MERGE 24 rows
```

A job that fails halfway and is retried, or an operator who reruns yesterday "to be sure", doubles the day's revenue with append. MERGE on the order id gives the same table however many times it runs, which is what makes retries and reruns safe.

### Step 2: keep history with a type-2 dimension

Customers change plans. If the warehouse only keeps the current plan, every past order is attributed to whatever plan the customer has today.

```python
dim = None
for day in range(30):
    dim = scd2_apply(dim, snapshots[day], day, "customer_id", ["plan", "country"])
print(f"{dim.customer_id.nunique()} customers, {len(dim)} versions, {dim.is_current.sum()} current")
example = dim[dim.customer_id == dim[~dim.is_current].customer_id.iloc[0]]
print(example.to_string(index=False))
as_of = as_of_join(orders, dim, "customer_id", "event_day")
current = orders.merge(dim[dim.is_current], on="customer_id")
print("revenue by plan at the time of the order:", as_of.groupby("plan").amount.sum().round(0).to_dict())
print("revenue by today's plan:                 ", current.groupby("plan").amount.sum().round(0).to_dict())
```

Expected output:

```text
235 customers, 396 versions, 235 current
 customer_id  plan country  valid_from   valid_to  is_current
           0 basic      US           0          5       False
           0   pro      US           5 1000000000        True
revenue by plan at the time of the order: {'basic': 4913.0, 'pro': 9891.0}
revenue by today's plan:                  {'basic': 5202.0, 'free': 1161.0, 'pro': 8440.0}
```

With history, revenue goes only to the plans that actually paid. Joined to today's plan, over a thousand of revenue is credited to the free plan (customers who paid and then downgraded) and pro revenue is understated. The same bug in a training set is label leakage: features computed from the current state of an entity, joined to labels from the past ([5.12](../12-feature-pipelines-and-feature-stores/README.md) builds point-in-time correct training sets on this idea).

### Step 3: incremental loads and late data

Load the orders once a day, only taking rows above the previous run's high-water mark. Compare three choices against the full table.

```python
truth = orders.amount.sum()
for name, col, lookback in [("event-time watermark", "event_day", 0), ("arrival-time watermark", "arrival_day", 0),
                            ("event-time + 3-day lookback", "event_day", 3)]:
    table = incremental_load(orders, range(33), col, lookback)
    print(f"{name:28} rows {len(table):4d} of {len(orders)}, revenue {table.amount.sum():9.2f} of {truth:.2f}")
```

Expected output:

```text
event-time watermark         rows  747 of 825, revenue  13345.90 of 14803.30
arrival-time watermark       rows  825 of 825, revenue  14803.30 of 14803.30
event-time + 3-day lookback  rows  825 of 825, revenue  14803.30 of 14803.30
```

With an event-time watermark, every order that arrived after its day's run is lost for good: about one in ten rows, and 10% of the revenue. Using the arrival time as the watermark loads each row exactly when it shows up. A lookback window also catches them, provided the lookback covers the maximum delay, and MERGE stops the reprocessed rows from being counted twice. Measure your data's arrival delays before choosing.

### Step 4: backfills by overwriting partitions

A daily revenue-by-customer table was built with a currency conversion rate of 1.0, but days 10 to 19 should have used 1.1. Backfill those days, then rerun the backfill by accident.

```python
table = write_partitions({}, orders, range(30), fx=1.0)
before = table_total(table)
expected = before + 0.1 * orders[orders.event_day.between(10, 19)].amount.sum()
for mode in ["overwrite", "append"]:
    t = write_partitions(table, orders, range(10, 20), fx=1.1, mode=mode)
    t = write_partitions(t, orders, range(10, 20), fx=1.1, mode=mode)
    print(f"{mode:9}: total after two backfills {table_total(t):10.2f} (expected {expected:.2f})")
```

Expected output:

```text
overwrite: total after two backfills   15258.37 (expected 15258.37)
append   : total after two backfills   24814.84 (expected 15258.37)
```

Overwriting partitions makes the backfill a pure function of each day's input: running it twice is the same as once, days outside the range are untouched, and the days can be recomputed in parallel. Appending turns the fix into a new bug.

### Step 5: data contracts and schema evolution

The orders table has consumers (a revenue dashboard, a churn model). Write its contract, validate a bad batch, and check proposed schema changes.

```python
contract = Contract({"order_id": {"type": "str"}, "customer_id": {"type": "int"},
                     "amount": {"type": "float"}, "event_day": {"type": "int"},
                     "currency": {"type": "str", "nullable": True, "allowed": ["EUR", "USD"]}}, key="order_id")
bad = orders.head(6).copy()
bad["currency"] = ["EUR", "USD", "GBP", None, "EUR", "EUR"]
bad.loc[2, "amount"] = None
bad.loc[5, "order_id"] = bad.loc[4, "order_id"]
print("problems:", contract.validate(bad))
changes = {
    "add a nullable column": Contract({**contract.columns, "coupon": {"type": "str", "nullable": True}}),
    "rename amount to total": Contract({**{k: v for k, v in contract.columns.items() if k != "amount"},
                                        "total": {"type": "float"}}),
    "add GBP": Contract({**contract.columns, "currency": {"type": "str", "nullable": True, "allowed": ["EUR", "USD", "GBP"]}}),
}
for name, new in changes.items():
    issues = compatible_change(contract, new)
    print(f"{name:24} {'compatible' if not issues else 'BREAKING: ' + '; '.join(issues)}")
```

Expected output:

```text
problems: ['amount: 1 nulls', "currency: 1 values outside ['EUR', 'USD']", 'order_id: 1 duplicate keys']
add a nullable column    compatible
rename amount to total   BREAKING: removed column amount; added required column total
add GBP                  BREAKING: currency: new values ['GBP']
```

The validation catches the three faults that would otherwise surface weeks later as a strange dashboard or a degraded model. The compatibility check is what a schema registry or a CI job runs before a producer deploys: adding a nullable column is safe, renaming a column breaks every query and feature that reads it, and a new currency code breaks any consumer that assumed only two.

### Step 6: snapshots, time travel and safe deletes

Store the orders as immutable files plus a version log. Load three days, delete one customer's orders (a privacy request), and read the table as it was before.

```python
t = SnapshotTable()
for day in range(3):
    t.commit(add=[orders[orders.event_day == day]], expected_version=len(t.versions) - 1)
victim = int(orders.customer_id.iloc[0])
v_before = len(t.versions) - 1
t.delete_where(lambda df: df.customer_id == victim, expected_version=v_before)
print(f"versions: {len(t.versions)}, files stored: {len(t.files)}, files in latest version: {len(t.versions[-1])}")
print(f"rows now {len(t.read())}, at version {v_before}: {len(t.read(v_before))}, customer {victim} rows now "
      f"{(t.read().customer_id == victim).sum()}")
try:
    t.commit(add=[orders[orders.event_day == 3]], expected_version=v_before)
except RuntimeError as e:
    print("stale writer:", e)
```

Expected output:

```text
versions: 5, files stored: 4, files in latest version: 3
rows now 67, at version 3: 69, customer 86 rows now 0
stale writer: conflict: table is at version 4, expected 3
```

The delete rewrote only the files that held the customer's rows; every earlier version is still readable, which is how a bad write is rolled back or a training set is reproduced exactly. A writer that started before the delete and tries to commit on top of the old version is rejected instead of silently undoing it. Time travel has a privacy cost: the old files still contain the deleted rows until they are vacuumed, so retention must be set with deletion requests in mind ([16.3](../../16-safety-ethics-law/03-privacy-and-federated-learning/README.md)).

## Use it

Warehouses and lakehouse engines run the same operations in SQL. DuckDB (in-process, no server) supports `MERGE INTO`:

```python
import duckdb
con = duckdb.connect()
con.execute("CREATE TABLE warehouse AS SELECT * FROM day5 LIMIT 0")
for _ in range(2):
    con.execute("""MERGE INTO warehouse USING day5 ON warehouse.order_id = day5.order_id
                   WHEN MATCHED THEN UPDATE SET amount = day5.amount
                   WHEN NOT MATCHED THEN INSERT *""")
print("rows after two MERGEs:", con.execute("SELECT count(*) FROM warehouse").fetchone()[0], "of", len(day5))
```

Expected output:

```text
rows after two MERGEs: 24 of 24
```

dbt builds incremental models with `is_incremental()` and `unique_key` (a MERGE), and snapshots as type-2 dimensions; Airflow and Dagster schedule partitioned, backfillable jobs; Delta Lake, Iceberg and Hudi add snapshot logs, time travel and MERGE to files in object storage; Great Expectations, Soda and dbt tests implement contracts.

## Common mistakes

- **Appending in a job that can be retried.** Every retry duplicates rows. Use MERGE on a key or overwrite partitions.
- **Overwriting dimension attributes in place.** Past facts are then joined to today's values; keep type-2 history when attributes matter for analysis or training.
- **Watermarking on event time when data arrives late.** Late rows are skipped forever; use arrival time or a lookback window with MERGE.
- **Backfilling by hand-written UPDATEs.** Make partitions pure functions of their inputs and recompute them.
- **Changing a schema without checking consumers.** Renames and type changes break silently; check compatibility in CI.
- **Relying on time travel for deletions.** Old snapshots keep deleted data until vacuumed; set retention deliberately.

## Summary

- MERGE and partition overwrites are idempotent; appends are not.
- Type-2 dimensions keep every version with validity intervals; as-of joins attach the version valid at the time of each fact.
- Event-time watermarks lose late data; arrival-time watermarks or lookback windows with MERGE do not.
- Pure, partitioned jobs make backfills safe and parallel.
- Data contracts catch bad batches; compatibility rules catch breaking schema changes before they ship.
- Snapshot logs over immutable files give atomic commits, time travel and copy-on-write deletes.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kimball, R., Ross, M. (2013). *The Data Warehouse Toolkit*, 3rd ed. Wiley. (Slowly changing dimensions, chapter 5.)
- Akidau, T. et al. (2015). The Dataflow model: a practical approach to balancing correctness, latency, and cost in massive-scale, unbounded, out-of-order data processing. *VLDB 2015*.
- Beauchemin, M. (2018). Functional data engineering: a modern paradigm for batch data processing. https://maximebeauchemin.medium.com/functional-data-engineering-a-modern-paradigm-for-batch-data-processing-2327ec32c42a
- Armbrust, M. et al. (2020). Delta Lake: high-performance ACID table storage over cloud object stores. *VLDB 2020*.
- Reis, J., Housley, M. (2022). *Fundamentals of Data Engineering*. O'Reilly.
- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapter 4 (encoding and schema evolution).
