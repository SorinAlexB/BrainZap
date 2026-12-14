# 15.9 Batch processing

> Track: **Deep** · Time: ~85 min · Prerequisites: [15.6 Partitioning and sharding](../06-partitioning/README.md), [15.3 Storage engines: B-trees and LSM trees](../03-storage-engines/README.md), [5.8 Big data tools: DuckDB and Spark](../../05-data-science/08-big-data-tools/README.md)
>
> You will be able to: describe a batch job as a pipeline of immutable inputs and outputs, write a MapReduce job (with a combiner) from scratch, implement sort-merge, broadcast hash and partitioned hash joins and say when each wins, fix a skewed join by salting, and explain how a dataflow engine differs from chained MapReduce jobs and how it recovers a lost partition from lineage.

This chapter accompanies chapter 10 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "Batch Processing". Text is paraphrased; the simulators and experiments are our own. The MapReduce and dataflow code in `src/` is an in-process model: it counts records moved and records per worker, which is what explains the behaviour of real clusters, but it does not run in parallel and never touches a disk.

**Origin.** The pipe was added to Unix in the early 1970s at Doug McIlroy's urging; the design habits that came with it (small tools, text as the common interface) are collected in [McIlroy et al. 1978](#references). MapReduce was described by Dean and Ghemawat at Google ([Dean and Ghemawat 2004](#references)); Hadoop is an open-source implementation that began in the mid-2000s. Spark's central idea, resilient distributed datasets that recover from lineage, is due to Zaharia and colleagues ([Zaharia et al. 2012](#references)). Pregel, Google's bulk-synchronous model for graph computation, was published by Malewicz and colleagues in 2010 ([Malewicz et al. 2010](#references)).

## Why this matters

Most of the data that trains and evaluates a model was produced by a batch job. Click logs are joined to impression logs and to labels to build a training set; a nightly job recomputes user features; every product in the catalogue is embedded once and the vectors are loaded into a search index; a held-out set is scored by an offline evaluation job; a web corpus is deduplicated by grouping documents on a hash. All of these have the same shape: read a large immutable input, transform it, write a new immutable output, and be able to rerun the whole thing when you discover a bug. The same four or five ideas keep reappearing in Spark, Beam, dbt, Airflow, and in the data pipelines in [14.9 MLOps pipelines and CI/CD for models](../../14-ml-production/09-mlops-pipelines-and-ci-cd/README.md). Understanding joins and skew explains why one "simple" join takes ten hours on a cluster, because one user has a thousand times more events than the rest.

## Intuition

Take a web server log, one request per line, and ask for the five most requested URLs. On a Unix machine you would write

```bash
awk '{print $2}' access.log | sort | uniq -c | sort -rn | head -5
```

Each tool does one job on lines of text and does not know about the others. `sort` can handle files larger than memory because it spills sorted runs to disk and merges them. Nothing modifies the input: if the answer looks wrong you fix the command and run it again. That is the entire philosophy of batch processing: immutable inputs, no side effects, composition by a uniform interface, and rerun-on-failure instead of repair.

MapReduce spreads that pipeline over many machines. The `awk` step becomes a **map** function run next to every chunk of the input; the `sort` becomes the **shuffle**, which routes all lines with the same key to the same machine and sorts them; `uniq -c` becomes a **reduce** function that sees one key at a time together with all of its values. Everything else (finding the data, restarting failed tasks, moving files) is the framework's job.

```mermaid
flowchart LR
    I1[input split 1] --> M1[map]
    I2[input split 2] --> M2[map]
    I3[input split 3] --> M3[map]
    M1 --> S{shuffle: partition by hash of key, sort}
    M2 --> S
    M3 --> S
    S --> R1[reduce, keys A..]
    S --> R2[reduce, keys M..]
    R1 --> O1[output file 1]
    R2 --> O2[output file 2]
```

## The idea, precisely

### The MapReduce model

A job is two user functions.

```text
map:    (k1, v1)        ->  list of (k2, v2)
reduce: (k2, list of v2) ->  list of output records
```

The framework runs `map` on every input record, groups all emitted pairs by `k2`, and calls `reduce` once per distinct `k2`, with the values of that key. Each reducer receives its keys in sorted order; the values of one key come in no particular order. An optional **combiner** runs inside each map task on that task's own output before it leaves the machine. For word count it turns `(the, 1), (the, 1), (the, 1)` into `(the, 3)` and shrinks the shuffle. A combiner is only legal when the reduce function stays correct if its input has been partly pre-aggregated: sums, counts, maxima and minima qualify; a mean does not, but (sum, count) pairs do.

**Fault tolerance** comes from the model rather than from clever machinery. Map and reduce functions have no side effects, inputs are never changed, and a task writes its output only when it finishes. If a machine dies, its tasks are simply started again on another machine with the same input and produce the same result. The cost is that every job writes its full output to the distributed file system (replicated, usually three times) before the next job can read it.

### Distributed file systems

MapReduce reads and writes files in a **distributed file system** (HDFS, which copies the design of Google's GFS). A central **NameNode** keeps the map from each file to its **blocks** and from each block to the machines that hold it; many **DataNodes** store the blocks themselves. Blocks are large (tens to hundreds of megabytes) so that the NameNode's table stays small and reads are mostly sequential. To survive machine failures, each block is stored on several machines, the **replication factor** (commonly 3), placed on distinct nodes. The price is storage: three copies mean 200% extra space.

**Erasure coding** gets durability for less space. The simplest code is **parity**, as in RAID 5: for k data blocks store one extra block that is their bytewise XOR. Any one lost block is the XOR of all the others, so a stripe tolerates one loss at an overhead of 1/k instead of 2. Stronger codes (**Reed-Solomon**) add m parity blocks and tolerate any m losses; they are used for cold data because rebuilding a block means reading k others. The scheduler also uses the replicas: it prefers to run a map task on a machine that already holds its block (**data locality**), so the input does not cross the network. Step 7 builds all of this in miniature.

### Joins

A batch job often needs to combine two datasets, say click events and a user table, on a key (`user_id`). Four standard strategies, from most general to most specialised:

1. **Sort-merge (reduce-side) join.** Map tasks over both inputs emit the record keyed by its join key and a tag for which side it came from. The shuffle brings every record with the same join key to the same reducer. Using a **secondary sort**, the key is (join key, tag) while the grouping is on the join key alone: the reducer receives one group in which all left-side records come first, keeps those in memory, and streams the right-side records past them. It works for any input sizes and needs no assumption about the data, at the price of shuffling both inputs fully.
2. **Broadcast hash (map-side) join.** If one side is small enough to fit in memory, each map task loads it into a hash table and streams its split of the large input, looking each record up. There is no shuffle and no reduce phase. The cost is that the small table is copied once per map task.
3. **Map-side merge join.** If both inputs are partitioned the same way *and* sorted by the join key, a mapper reads one partition of each and merges them like the merge step of an SSTable compaction ([15.3](../03-storage-engines/README.md)): two pointers, almost no memory, no hash table, no shuffle. It again needs earlier jobs to have left the data in that layout.
4. **Partitioned hash join.** If both inputs are already partitioned the same way (the same hash of the join key and the same number of partitions), then bucket *i* of the left only meets bucket *i* of the right, and each bucket is joined by hash table. Only one bucket of one side has to fit in memory. This needs the earlier jobs that produced the inputs to have written them in that layout.

A reduce-side join groups by a key, so a **hot key** is a problem: all of its records arrive at one reducer, which finishes long after the others (the straggler). The remedy used by systems like Pig and Hive is to split the hot key. The large side's records for a hot key are spread randomly or round-robin over *s* sub-keys ("salts"), and the other side's records for that key are replicated *s* times, once per sub-key. Every sub-key still sees all the matching records of the other side, but the work is divided *s* ways. Hot keys are found by sampling, or declared by hand.

### Beyond MapReduce: dataflow engines

Chains of MapReduce jobs are clumsy. Every job reads its input from, and writes its output to, the distributed file system, and the next job cannot start until the previous one is completely finished. Mappers are often identity functions that only re-read what the previous reducers wrote. **Dataflow engines** (Spark, Flink, Tez and their relatives) treat a whole workflow as one directed acyclic graph of operators. Narrow operators (map, filter, flat-map) work partition by partition and are **fused** into one task that streams records through; only a wide operator, which needs all records with the same key together (group by, join, reduce by key), forces a shuffle and starts a new **stage**. Intermediate results live in memory or are spilled to local disk, not replicated to the file system.

To still recover from failures, Spark remembers the **lineage** of every dataset: which parent it came from and which deterministic function produced it. A lost partition is recomputed by replaying that function on its parent partition. For narrow steps only the matching partition upstream has to be recomputed; behind a shuffle, a lost output partition needs a contribution from every upstream partition, which is why engines also keep shuffle files on disk. Recomputation only reproduces the lost data if the operators are deterministic: a step that uses the clock, a random number without a fixed seed, or iterates a hash table in an order that changes between runs, can produce different data on the second try, and downstream partitions then disagree with each other.

Iterative graph algorithms such as PageRank run for tens of supersteps. Expressed as chained MapReduce jobs they re-read and re-write the whole graph on every iteration; Pregel and its descendants keep the graph in memory and send messages along edges once per superstep. Exercise 5 implements PageRank as one MapReduce job per iteration so you can see what that costs, and Step 9 runs it Pregel style.

### Hadoop compared with distributed databases

Massively parallel processing (**MPP**) databases (Teradata and its descendants) also run SQL queries across many machines. The differences are of emphasis. A database requires you to model the data up front and load it into its own format. Hadoop's file system accepts any bytes, so you can **dump data first and decide its structure later** (schema-on-read, the **data lake**, [15.2](../02-data-models-and-query-languages/README.md)), which is valuable when the hard part is getting several teams' data into one place. For processing, an MPP database offers SQL, while MapReduce and its successors let you run arbitrary code: feature extraction, image decoding, model scoring, anything you can write as a function. Today the two are converging: SQL engines run on top of the file system, and databases can call user code.

The other difference is how they treat **faults**. A query on an MPP database usually aborts if one node fails and is rerun from the start; queries are short, and failures rare. MapReduce is designed for **frequent faults**: it retries a single task and writes intermediate results to disk, because jobs run for hours, and, in the environment DDIA describes, tasks can be killed at any time to make room for higher priority work. DDIA cites a Google figure of roughly 5% probability that a low-priority task is preempted in an hour; treat it as an illustrative rate. A 10-minute task is then lost with probability p = 0.05/6 ≈ 0.0083, and a job of 100 tasks finishes with no loss with probability (1 − p)¹⁰⁰ ≈ 0.43. If the whole job had to restart on any loss, you would expect 1/0.43 ≈ 2.3 complete attempts; with per-task retry the job costs only 1/(1 − p) ≈ 1.008 runs per task. Step 8 computes this and checks it by simulation.

### Pregel: graph processing

Iterative graph algorithms (shortest paths, PageRank, label propagation) need many rounds. Written as MapReduce each round re-reads and re-writes the whole graph. **Pregel**, the bulk-synchronous parallel model of Google, keeps the graph in memory and works in **supersteps**. In each one, every active vertex receives the messages sent to it in the previous superstep, updates its own state, sends messages along edges, and may **vote to halt**. A halted vertex is woken only by a message; the computation ends when every vertex has halted and no message is in flight. Because messages are delivered at superstep boundaries, a failure is handled by **checkpointing** all vertex states every few supersteps and, after a failure, rolling everyone back to the last checkpoint. Step 9 builds a runner and two programs.

### What batch jobs produce

A batch job's output is rarely a report. In ML systems it is a search or vector index built offline, a table of features loaded into a key-value store, a set of Parquet files for the next training run. The right way to load a store is to build the files offline and swap them in at once, rather than to send millions of single-row writes from inside the reducers: a failed and retried task would write twice, and a half-finished job would leave the store half updated. This is the same argument as for immutable inputs.

## Build it

The code is in [`src/batch_data.py`](src/batch_data.py) (seeded synthetic logs), [`src/mapreduce_sim.py`](src/mapreduce_sim.py) (one MapReduce job and four joins), [`src/dataflow_mini.py`](src/dataflow_mini.py) (a lineage-based dataflow engine), [`src/dfs_sim.py`](src/dfs_sim.py) (blocks, replicas, parity, faults) and [`src/pregel_sim.py`](src/pregel_sim.py) (supersteps).

### Step 1: the Unix pipeline, in the shell and in Python

We generate a 20,000-line log, run the real pipeline from the introduction with `subprocess`, and compare it with a Python version that does the same thing: take a field, sort, group runs of equal lines, count, sort again.

```python
import itertools
import os
import shutil
import subprocess
import tempfile

from batch_data import log_lines, make_events, make_users, split

events = make_events(20000, 500, seed=1)
lines = log_lines(events)                       # "user_id url status"


def top_urls_python(lines, k=5):
    urls = sorted(line.split()[1] for line in lines)                   # awk | sort
    counted = [(len(list(g)), url) for url, g in itertools.groupby(urls)]   # uniq -c
    return sorted(counted, key=lambda cu: (-cu[0], cu[1]))[:k]          # sort -rn | head


def top_urls_shell(lines, k=5):
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write("\n".join(lines) + "\n")
    cmd = f"awk '{{print $2}}' {f.name} | sort | uniq -c | sort -k1,1nr -k2,2 | head -{k}"
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"}).stdout
    os.unlink(f.name)
    return [(int(c), u) for c, u in (row.split() for row in out.splitlines())]


py = top_urls_python(lines)
for count, url in py:
    print(f"{count:>6}  {url}")
if shutil.which("awk") and shutil.which("sort") and shutil.which("uniq"):
    print("same as the real shell pipeline:", top_urls_shell(lines) == py)
```

```text
  5525  /home
  3431  /search
  2402  /item/1
  1746  /item/2
  1415  /item/3
same as the real shell pipeline: True
```

The two agree. The shell version keeps working when the input is larger than memory, because `sort` spills sorted runs to disk and merges them; our Python version holds the list in memory. The uniform interface (lines of text on a pipe) is why `sort` and `awk` need no knowledge of each other.

### Step 2: a MapReduce job, and what the combiner saves

`run_job` runs map over each input split, optionally combines inside each map task, routes every pair to a reducer by a stable hash of its key, sorts and groups at each reducer, and calls the reduce function per group. The job counts URLs again, this time with three reducers and the stats the framework would report.

```python
from mapreduce_sim import run_job

splits = split(lines, 4)                        # four input splits, so four map tasks
mapper = lambda line: [(line.split()[1], 1)]
reducer = lambda url, ones: [(url, sum(ones))]

for name, combiner in (("no combiner", None), ("with combiner", lambda url, ones: [sum(ones)])):
    out, stats = run_job(splits, mapper, reducer, n_reducers=3, combiner=combiner)
    print(f"{name:<14} pairs emitted by maps: {stats.map_output}  shuffled: {stats.shuffled:>5}  "
          f"per reducer: {stats.reducer_load}  output records: {stats.output}")
top = sorted(out, key=lambda kv: (-kv[1], kv[0]))[:5]
print("top 5 agrees with the shell pipeline:", [(c, u) for u, c in top] == py)
```

```text
no combiner    pairs emitted by maps: 20000  shuffled: 20000  per reducer: [4578, 10912, 4510]  output records: 10
with combiner  pairs emitted by maps: 20000  shuffled:    40  per reducer: [12, 20, 8]  output records: 10
top 5 agrees with the shell pipeline: True
```

Without the combiner every one of the 20,000 emitted pairs crosses the network. With it, each map task ships at most one pair per distinct URL. The final counts are the same because summing partial sums is the same as summing everything.

### Step 3: the sort-merge join

Users are the left side (a small table with unique keys, so it can be buffered), events the right side. The mapper tags each record; the key is `((join key, salt), tag)` and grouping uses the first component, so each reducer sees the user record first and then that user's events.

```python
from mapreduce_sim import sort_merge_join

users = make_users(500, seed=0)
events = make_events(20000, 500, seed=1)
joined, stats = sort_merge_join(split(users, 2), split(events, 4), lambda u: u[0], lambda e: e[1], n_reducers=4)
print("joined rows:", len(joined), "of", len(events), "events (events of users missing from the table drop out)")
print("example row:", joined[0])
print("pairs shuffled:", stats.shuffled, "= users", len(users), "+ events", len(events))

small_users = [[(1, "DE"), (2, "FR"), (3, "IN")]]
small_events = [[(10, 1, "/home"), (11, 1, "/cart"), (12, 3, "/help")]]
for how in ("inner", "left"):
    rows, _ = sort_merge_join(small_users, small_events, lambda u: u[0], lambda e: e[1], how=how, n_reducers=2)
    print(f"{how:<6}", sorted(rows, key=lambda r: (r[0][0], r[1] or ())))
```

```text
joined rows: 19795 of 20000 events (events of users missing from the table drop out)
example row: ((20, 'BR'), (59, 20, '/about'))
pairs shuffled: 20500 = users 500 + events 20000
inner  [((1, 'DE'), (10, 1, '/home')), ((1, 'DE'), (11, 1, '/cart')), ((3, 'IN'), (12, 3, '/help'))]
left   [((1, 'DE'), (10, 1, '/home')), ((1, 'DE'), (11, 1, '/cart')), ((2, 'FR'), None), ((3, 'IN'), (12, 3, '/help'))]
```

Both inputs are shuffled in full, once. A left outer join keeps user 2, who has no events, paired with `None`; the inner join drops it.

### Step 4: broadcast and partitioned hash joins, checked against pandas

Same inputs, two cheaper strategies, and an independent check with `pandas.merge`.

```python
import pandas as pd
from mapreduce_sim import broadcast_hash_join, partitioned_hash_join

b_rows, b_stats = broadcast_hash_join(split(events, 4), users, lambda e: e[1], lambda u: u[0])
p_rows = partitioned_hash_join(users, events, lambda u: u[0], lambda e: e[1], n_buckets=4)
expected = pd.DataFrame(users, columns=["uid", "country"]).merge(
    pd.DataFrame(events, columns=["eid", "uid", "url"]), on="uid")

ids = {"sort-merge": sorted(e[0] for _, e in joined), "broadcast hash": sorted(e[0] for e, _ in b_rows),
       "partitioned hash": sorted(e[0] for _, e in p_rows), "pandas merge": sorted(expected.eid)}
print({name: (len(v), v == ids["pandas merge"]) for name, v in ids.items()})
print(f"records moved by the shuffle: sort-merge {stats.shuffled}; broadcast 0, but it copied the "
      f"{len(users)}-row table to {b_stats['map_tasks']} map tasks = {b_stats['broadcast_records']} records")
```

```text
{'sort-merge': (19795, True), 'broadcast hash': (19795, True), 'partitioned hash': (19795, True), 'pandas merge': (19795, True)}
records moved by the shuffle: sort-merge 20500; broadcast 0, but it copied the 500-row table to 4 map tasks = 2000 records
```

All four strategies return exactly the same set of joined rows. The difference is in what they move: sort-merge shuffles both tables, broadcast moves nothing through a shuffle but copies the small table to every map task, so it wins when copying the small table to every map task (small x number of map tasks records) is much less than shuffling both tables (small + large records). In a real cluster with thousands of map tasks and a table of a few hundred megabytes the copy is still usually far cheaper than shuffling terabytes of events.

The fourth strategy, the map-side merge join, needs both inputs partitioned and sorted alike. Our version does the partitioning and sorting itself and then merges with two pointers; it must return the same rows.

```python
from mapreduce_sim import map_side_merge_join

m_rows = map_side_merge_join(users, events, lambda u: u[0], lambda e: e[1], n_partitions=4)
print("merge join rows:", len(m_rows), "| same events as pandas:", sorted(e[0] for _, e in m_rows) == ids["pandas merge"])
```

Expected output:

```text
merge join rows: 19795 | same events as pandas: True
```

### Step 5: a hot key, and salting

Now user 0 produces 40 percent of all events. A reduce-side join sends all of them to one reducer. We measure the load per reducer as records received and the imbalance (heaviest reducer divided by the mean), then salt the hot key over four sub-keys.

```python
skewed = make_events(20000, 500, hot_share=0.4, seed=1)
plain, s_plain = sort_merge_join(split(users, 2), split(skewed, 4), lambda u: u[0], lambda e: e[1], n_reducers=4)
salted, s_salt = sort_merge_join(split(users, 2), split(skewed, 4), lambda u: u[0], lambda e: e[1], n_reducers=4,
                                 hot_keys={0}, salts=4)
print("plain :", s_plain.reducer_load, f"imbalance {s_plain.imbalance:.2f}")
print("salted:", s_salt.reducer_load, f"imbalance {s_salt.imbalance:.2f}")
print("same result:", sorted(e[0] for _, e in plain) == sorted(e[0] for _, e in salted))
```

```text
plain : [2732, 2832, 3506, 11430] imbalance 2.23
salted: [4724, 4824, 5498, 5457] imbalance 1.07
same result: True
```

Salting does not make the join cheaper in total (the hot user's single record is copied four times, a tiny cost), but it replaces one reducer that holds almost everything with four that share it, so the job finishes when the average reducer does, not when the unluckiest one does. Without salting, more than half of all shuffled records land on a single reducer.

### Step 6: dataflow, stages and lineage

The mini engine builds a word count lazily and shows the stages it will run.

```python
from dataflow_mini import Dataset, wordcount_dataflow

parts = split([f"{u} {url}" for _, u, url in events], 4)
ds = wordcount_dataflow(parts)
print("stages:", ds.stages())
result = ds.collect()
print("distinct keys:", len(result), "| records shuffled after map-side combining:", ds.shuffled,
      "| tasks run:", ds.total_tasks())

before = ds.total_tasks()
ds.lose_partition(1)                           # a machine dies and takes partition 1 of every dataset with it
print("after losing partition 1, same result:", ds.collect() == result, "| extra tasks:", ds.total_tasks() - before)
```

```text
stages: [['source', 'flat_map', 'map'], ['reduce_by_key']]
distinct keys: 511 | records shuffled after map-side combining: 2044 | tasks run: 8
after losing partition 1, same result: True | extra tasks: 2
```

Three narrow steps (read, split into words, make pairs) fuse into one stage and a single pass over each partition; only `reduce_by_key` starts a second stage. The shuffle moved far fewer records than the number of words because each partition combined its pairs first. The eight tasks are four fused map-stage tasks (read, split and pair up in one pass) and four reduce tasks. After the simulated failure, two extra tasks were needed: one map-stage task to rebuild the lost partition from its lineage and one reduce task, not a rerun of the whole job.

How much does skipping the intermediate files save? Take a three-step analysis: count words, group words by their count, then count how many words have each count. As three MapReduce jobs, each job's output is written to the distributed file system and read by the next. As one dataflow, only the final result is written.

```python
text = [line for line in lines[:3000]]
w = split(text, 4)

c1, _ = run_job(w, lambda l: [(x, 1) for x in l.split()], lambda x, ones: [(x, sum(ones))])
c2, _ = run_job([c1], lambda kv: [(kv[1], kv[0])], lambda n, words: [(n, sorted(words))])
c3, _ = run_job([c2], lambda kv: [(kv[0], len(kv[1]))], lambda n, ones: [(n, sum(ones))])
mr_written = len(c1) + len(c2) + len(c3)

flow = (Dataset.from_partitions(w).flat_map(str.split).map(lambda x: (x, 1)).reduce_by_key(lambda a, b: a + b)
        .map(lambda kv: (kv[1], 1)).reduce_by_key(lambda a, b: a + b))
final = flow.collect()
print("same final answer:", sorted(c3) == sorted(final))
print("records written to the file system: chained MapReduce", mr_written, "| dataflow", len(final))
```

```text
same final answer: True
records written to the file system: chained MapReduce 565 | dataflow 28
```

The saving here is small because the data is small; on a real cluster each of those intermediate outputs would be replicated to three machines, and each job would wait for the previous one to finish completely before starting.

### Step 7: a distributed file system in miniature

A file of 12 blocks is placed with 3 replicas on distinct nodes among 6. We fail every pair of nodes, then every triple, and count the failure sets that make some block unreadable. Then we compare the overhead with XOR parity over stripes of 4 data blocks, repair a lost block, and schedule the 12 map tasks with and without a preference for nodes that hold the block (2 task slots per node).

```python
import itertools

from dfs_sim import (count_fatal_failure_sets, make_stripe, place_replicas, recover_stripe, schedule_map_tasks,
                     split_file, storage_overhead_parity, storage_overhead_replication, unreadable_blocks)

nodes = [f"n{i}" for i in range(6)]
placement = place_replicas(12, nodes, replication=3, seed=0)
for k in (1, 2, 3):
    fatal, total = count_fatal_failure_sets(placement, nodes, k)
    print(f"{k} nodes down: {fatal} of {total} failure sets lose a block")

data = bytes(range(256)) * 4
blocks = split_file(data, 64)[:8]
stripes = [make_stripe(blocks[i:i + 4]) for i in (0, 4)]
lost = [list(s) for s in stripes]
lost[0][2] = None                                  # one block of stripe 0 is gone
repaired = recover_stripe(lost[0])
print("XOR repair exact:", repaired == stripes[0])
try:
    lost[1][0], lost[1][1] = None, None
    recover_stripe(lost[1])
except ValueError as err:
    print("two losses in one stripe:", err)
print(f"extra space per byte: 3 replicas {storage_overhead_replication(3):.2f}, XOR parity with k=4 {storage_overhead_parity(4):.2f}")

for prefer in (True, False):
    r = schedule_map_tasks(placement, nodes, slots_per_node=2, prefer_local=prefer, seed=1)
    print(f"prefer local = {prefer!s:<5}: {r['local']} local and {r['remote']} remote map tasks")
```

Expected output:

```text
1 nodes down: 0 of 6 failure sets lose a block
2 nodes down: 0 of 15 failure sets lose a block
3 nodes down: 9 of 20 failure sets lose a block
XOR repair exact: True
two losses in one stripe: XOR parity can repair only one lost block
extra space per byte: 3 replicas 2.00, XOR parity with k=4 0.25
prefer local = True : 11 local and 1 remote map tasks
prefer local = False: 4 local and 8 remote map tasks
```

With three replicas on distinct nodes, losing any two nodes never loses a block, and losing three sometimes does (the 9 sets are exactly those that hold all three copies of some block). Parity gives one-loss protection for a quarter of the space, but cannot repair two losses in one stripe (Reed-Solomon, not built here, would). A locality-aware scheduler makes 11 of the 12 tasks local, because with 3 replicas on 6 nodes nearly every task has a free replica holder; a blind one gets only a third here (about half in expectation).

### Step 8: why per-task retry beats restarting the job

```python
from dfs_sim import expected_task_runs, simulate_attempts, survival_probability

p = 0.05 / 6                         # a 10-minute task, at 5% preemption per task-hour
print(f"p(task lost) = {p:.4f}; a 100-task job survives untouched with probability {survival_probability(p, 100):.3f}")
for retry in (True, False):
    formula = expected_task_runs(p, 100, retry)
    simulated = simulate_attempts(p, 100, retry, trials=2000, seed=0)
    print(f"{'retry the failed task' if retry else 'restart the whole job':<22} formula {formula:7.1f} task runs | simulated {simulated:7.1f}")
```

Expected output (the second formula slightly overcounts, because a failed attempt stops early):

```text
p(task lost) = 0.0083; a 100-task job survives untouched with probability 0.433
retry the failed task  formula   100.8 task runs | simulated   100.8
restart the whole job  formula   230.9 task runs | simulated   158.9
```

Retrying only the failed task costs about 1% extra work; restarting the job costs more than twice the work in the formula and about 1.6 times in the simulation (a failed attempt stops at its first failure, which the formula ignores). The longer the job and the more tasks, the more drastic the difference, which is why MapReduce pays for writing intermediate results to disk.

### Step 9: Pregel supersteps

`pregel(graph, compute, init_state, ...)` runs vertex programs. Shortest paths: the state is the best distance known; a vertex that improves it sends its neighbours their new candidate and then halts. PageRank: every vertex sends rank/out-degree along each edge each superstep. Both are checked against networkx, and a worker failure is simulated.

```python
import math
import random

import networkx as nx

from pregel_sim import pagerank_program, pregel, sssp_program

rng = random.Random(1)
g = nx.gnp_random_graph(40, 0.07, seed=1, directed=True)
for u, v in g.edges:
    g[u][v]["weight"] = rng.randint(1, 9)

compute, init = sssp_program(source=0)
dist, stats = pregel(g, compute, init, max_supersteps=100)
reference = nx.single_source_dijkstra_path_length(g, 0)
print("reachable vertices:", len(reference), "| unreachable stay at infinity:",
      sum(1 for v in dist if dist[v] == math.inf))
print("SSSP equals Dijkstra:", all(dist[v] == reference[v] for v in reference))
print("messages per superstep:", stats["messages"], "| supersteps:", stats["supersteps"])

again, stats2 = pregel(g, compute, init, 100, checkpoint_every=2, fail_at=4)
print("failure at superstep 4, rollback to the checkpoint:", stats2["recomputed"], "supersteps redone | same distances:",
      again == dist, "| same message counts:", stats2["messages"] == stats["messages"])

h = nx.gnp_random_graph(50, 0.08, seed=2, directed=True)
for v in h:
    if h.out_degree(v) == 0:
        h.add_edge(v, (v + 1) % 50)                  # no dangling vertices
pr_compute, pr_init = pagerank_program(50, damping=0.85, iterations=200)
ranks, pr_stats = pregel(h, pr_compute, pr_init, max_supersteps=300)
expected = nx.pagerank(h, alpha=0.85, tol=1e-12, max_iter=1000)
print("PageRank max difference from networkx:", f"{max(abs(ranks[v] - expected[v]) for v in h):.1e}",
      "| sum of ranks:", round(sum(ranks.values()), 6))
print("PageRank messages per superstep (first 3):", pr_stats["messages"][:3], "= number of edges", h.number_of_edges())
```

Expected output:

```text
reachable vertices: 37 | unreachable stay at infinity: 3
SSSP equals Dijkstra: True
messages per superstep: [6, 13, 29, 25, 29, 21, 15, 3, 0] | supersteps: 9
failure at superstep 4, rollback to the checkpoint: 2 supersteps redone | same distances: True | same message counts: True
PageRank max difference from networkx: 1.2e-12 | sum of ranks: 1.0
PageRank messages per superstep (first 3): [180, 180, 180] = number of edges 180
```

The shortest-path run shows the characteristic wave: few messages at first, a peak as the frontier widens, then none, and the run stops by itself because every vertex has halted. After a simulated failure the computation resumes from the latest checkpoint (the checkpoint at superstep 2), redoes two supersteps, and ends in exactly the same state; that works because vertex programs are deterministic. PageRank sends one message per edge per superstep until its fixed number of iterations is done.

## Use it

In practice you would write these jobs in SQL or in a dataframe API and let an engine choose the strategy. The same join and aggregation in `pandas` and in DuckDB, an in-process analytical SQL engine, give the same answer as our MapReduce version. (Spark would look like the DuckDB code with `spark.sql(...)`; it is not installed here.)

```python
import duckdb

users_df = pd.DataFrame(users, columns=["uid", "country"])
events_df = pd.DataFrame(events, columns=["eid", "uid", "url"])

by_pandas = (users_df.merge(events_df, on="uid").groupby(["country", "url"]).size().rename("n").reset_index()
             .sort_values(["country", "n", "url"], ascending=[True, False, True]))
by_duckdb = duckdb.sql("""
    SELECT u.country, e.url, COUNT(*) AS n
    FROM users_df u JOIN events_df e ON u.uid = e.uid
    GROUP BY u.country, e.url
    ORDER BY u.country, n DESC, e.url
""").df()

# the same thing with our MapReduce jobs: a join job, then a count job
pairs, _ = sort_merge_join(split(users, 2), split(events, 4), lambda u: u[0], lambda e: e[1])
counts, _ = run_job([[((u[1], e[2]), 1) for u, e in pairs]], lambda kv: [kv], lambda k, ones: [(k, sum(ones))])
by_mr = sorted(((c, url, n) for (c, url), n in counts), key=lambda r: (r[0], -r[2], r[1]))

print("rows:", len(by_pandas), len(by_duckdb), len(by_mr))
print("duckdb == pandas:", by_duckdb.values.tolist() == by_pandas.values.tolist())
print("mapreduce == pandas:", by_mr == [tuple(r) for r in by_pandas.values.tolist()])
print(by_duckdb.head(3).to_string(index=False))
```

```text
rows: 50 50 50
duckdb == pandas: True
mapreduce == pandas: True
country     url    n
     BR   /home 1153
     BR /search  711
     BR /item/1  491
```

All three agree. For a dataset that fits on one machine, DuckDB or pandas will beat any cluster, because they have no shuffle at all; a cluster is justified when the data or the compute does not fit. In a Spark session the equivalent join would show up in the query plan as a `BroadcastHashJoin` when one side is below a size threshold, a `SortMergeJoin` otherwise, and Spark 3's adaptive query execution can split skewed partitions at run time. These plan names and defaults change between versions, so check the documentation of the version you run.

## Common mistakes

1. **A combiner that changes the answer.** Averaging averages, or using a combiner for an operation that is not associative and commutative, gives a result that depends on how the input was split. Combine sufficient statistics (sum and count) instead.
2. **Ignoring skew.** A job that "uses 200 reducers" but whose key is `country` or `user_id` of a power user has one reducer doing most of the work and 199 idle. Look at the per-task times, not just the total.
3. **A non-deterministic operator inside a job that relies on recomputation.** Unseeded randomness, `now()`, or hash iteration order in a map or reduce step makes a retried task produce different output from the first try. Seed random generators by record, use a processing date passed as a parameter, and sort before emitting.
4. **Joining with the large table on the buffered side.** In the sort-merge join the left records of a key are held in memory. If the side that is sent first has many records per key (many events per user), the reducer may run out of memory; send the small or deduplicated side first.
5. **Writing job output with side effects.** Sending each reduced record to a live database from inside a task means that task retries and speculative copies write twice and a failed job leaves partial results. Write files, then load or swap them in once.

## Summary

- A batch job reads immutable input and writes new output with no side effects, so any failed piece can simply be rerun; this is the Unix philosophy at cluster scale.
- MapReduce: map emits pairs, the shuffle partitions by key hash and sorts, reduce sees each key with all its values. A combiner pre-aggregates inside map tasks and must not change the result.
- Joins: sort-merge ships both inputs and works for any size, using a secondary sort so the buffered side comes first; broadcast hash join needs a small side and no shuffle; partitioned hash join needs co-partitioned inputs.
- A hot key overloads one reducer. Salt it: spread the big side's records over sub-keys and replicate the other side's records across them.
- Dataflow engines run the whole workflow as one DAG, fuse narrow steps into stages, shuffle only at wide steps, and recover by replaying lineage, which requires deterministic operators.
- A distributed file system splits files into large blocks, replicates each on distinct nodes (or stores XOR or Reed-Solomon parity at lower overhead), and schedules tasks next to their data. MapReduce is built for frequent faults: with a 0.8% loss chance per task, a 100-task job survives untouched only 43% of the time, so retrying single tasks beats restarting jobs. Hadoop differs from MPP databases by accepting any data first (data lake) and any code.
- Pregel runs graph algorithms in supersteps with messages between them and vote-to-halt, recovering by rolling back to a checkpoint; a map-side merge join merges co-partitioned sorted inputs with two pointers.
- The main product of batch jobs in ML systems is data: training sets, features, embeddings and indexes, built offline and swapped in.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- <a id="references"></a>Kleppmann, M. (2017). *Designing Data-Intensive Applications*, chapter 10. O'Reilly.
- McIlroy, M. D., Pinson, E. N. and Tague, B. A. (1978). Unix time-sharing system: Foreword. *The Bell System Technical Journal* 57(6), 1899-1904.
- Ghemawat, S., Gobioff, H. and Leung, S.-T. (2003). The Google file system. *SOSP*, 29-43.
- Dean, J. and Ghemawat, S. (2004). MapReduce: simplified data processing on large clusters. *OSDI*, 137-150.
- Zaharia, M. et al. (2012). Resilient distributed datasets: a fault-tolerant abstraction for in-memory cluster computing. *NSDI*, 15-28.
- Malewicz, G. et al. (2010). Pregel: a system for large-scale graph processing. *SIGMOD*, 135-146.
- Apache Spark documentation, join strategy hints and adaptive query execution. https://spark.apache.org/docs/latest/
