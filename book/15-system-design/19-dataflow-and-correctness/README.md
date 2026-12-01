# 15.19 Dataflow systems and end-to-end correctness

> Track: **Deep** · Time: ~100 min · Prerequisites: [15.4 Encoding and evolution](../04-encoding-and-evolution/README.md), [15.10 Stream processing](../10-stream-processing/README.md), [15.12 Software architecture styles](../12-architecture-styles/README.md), [15.17 Faults, networks and clocks](../17-distributed-systems-faults-and-clocks/README.md)
>
> You will be able to: derive several views from one log and migrate between them gradually, choose between subscribing to data and querying it per request, place the boundary between work done at write time and work done at read time, make a retried request apply once with an end-to-end id, enforce uniqueness and run a multi-partition transfer without an atomic commit, separate integrity from timeliness, and audit a derived table with a Merkle tree.

This chapter accompanies chapter 12 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "The Future of Data Systems". It deliberately continues [15.12](../12-architecture-styles/README.md), which gives the basic argument for unbundling the database around a log (its Step 5 shows dual writes diverging and a log not); here we take the next steps, the application and correctness questions that follow. It is best read after [15.12](../12-architecture-styles/README.md) and uses the failure model of [15.17](../17-distributed-systems-faults-and-clocks/README.md). Text is paraphrased; all models are our own seeded simulations and their parameters are illustrative.

**Origin.** Saltzer, Reed and Clark argued in 1984 that a function such as reliable delivery can be completely and correctly implemented only with the knowledge of the endpoints, so lower layers can provide at most an optimisation ([Saltzer et al. 1984](#references)). Helland described apology-based, coordination-light business processes and idempotence at scale ([Helland 2007](#references)); Bailis and colleagues characterised which invariants can be kept without coordination ([Bailis et al. 2014](#references)). Merkle introduced the hash tree in 1987 ([Merkle 1988](#references)). The lambda architecture was proposed by Marz and Warren ([Marz and Warren 2015](#references)), and the case for a single stream-based pipeline came from Kreps in 2014 ([Kreps 2014](#references)). Lamport's 1978 paper gave the order of events used to reason about causality ([Lamport 1978](#references)).

## Why this matters

A machine-learning system is a pipeline of derived data: raw events become features, features become training sets and model scores, scores become decisions and reports. Each step is a function of the one before, written by a different team, kept in a different store. Three questions decide whether you can trust it. How do you change a derivation (a new feature definition, a new model) without a big-bang switch that you cannot undo? When a request is retried, a message redelivered or a job re-run, does the effect happen once? And how would you know if a derived table were wrong, because of a bug or a flipped bit, rather than finding out from a customer? This chapter answers each with a model small enough to run, and ends with the one principle underneath all of them: correctness is a property of the whole path from the user's request to the stored result, not of any one component along it.

## Intuition

Think of a newspaper archive. The raw material is a pile of dated clippings (the log). The reading room keeps several catalogues derived from it: by date, by subject, by author. If a new subject scheme is introduced, you do not close the reading room; a clerk builds the new catalogue from the clippings in the background, readers are sent to it a few at a time, and if it goes wrong, they go back to the old one, which was never touched. That is the shape of a gradual migration.

Now a reader hands in a request slip: "reserve this volume". The clerk files it, but the receipt gets lost, so the reader hands in the slip again. If every slip counts, the volume is reserved twice. If each slip has a number and the clerk keeps a book of numbers already seen, the second slip changes nothing. The number has to come from the reader (who knows it is the same request) and the check has to sit where the effect happens (the filing); a polite clerk at the front desk who remembers faces is not enough.

```mermaid
flowchart LR
    U[user request with id] --> L[(request log)]
    L --> P1[processor: debit] --> A[(account partition A)]
    L --> P2[processor: credit] --> B[(account partition B)]
    L --> V[derived views: old and new]
    A -.audit.-> M[Merkle comparison with recomputation]
```

## The idea, precisely

### Deriving data, and the limits of a total order

When one log is the source of truth and everything else is derived from it, the order of the log is the order every consumer sees, which makes reasoning easy. A total order, though, needs all events to pass through one place, and a single leader's throughput is finite. With several datacentres each with its own leader, with microservices that keep their own state, or with clients that work offline, no single order exists, and two events may be unordered although one caused the other. The classic trouble is a **causal dependency** across streams: a user revokes a model's access to a dataset in one stream, and a request using it arrives in another, and a consumer that sees them in the wrong order serves the request. Solutions exist (logical timestamps, carrying a version in the request, logging the read that led to a decision) but none is free. The practical rule is to keep events that must be ordered in one partition of one log.

### Batch and stream together

Reprocessing old data is how you change a derivation: re-read the log (or the archive) through the new code and build a new derived view, which is how a changed schema, a bug fix or a new model is rolled out. Batch is good at large reprocessing, stream at keeping the view fresh. The **lambda architecture** ran both side by side, with a batch layer producing a correct view and a stream layer a quick approximate one, merged at read time; it needs the same logic written twice, in two engines, and merged results. Newer systems use one engine for both (the stream processor replays history from the log) so a single code path serves both. The migration pattern is **gradual**: keep the old view, build the new one beside it from the same log, move readers over in steps, and drop the old one when satisfied. Rolling back means routing, not restoring data (Step 1).

### Unbundling, federated and unbundled

Databases bundle storage, indexes, replication, caches and views into one product. Two ways to put separate systems together: **federation** gives one query interface over many stores (unifying *reads*), and **unbundling** makes the stores consume a shared stream of changes (unifying *writes*). Creating an index is the template: the database takes a consistent snapshot of the table, builds the index, then applies the writes that arrived meanwhile; a derived view over a log does exactly that, with the log in place of the write-ahead log. Asynchronous event streams are loosely coupled: a slow or failed consumer does not block the producer, which is the benefit; the cost is that cross-system guarantees you had inside one database (read your own writes, atomic multi-store updates) must be rebuilt by design.

### Applications around dataflow

Application code can be seen as a **derivation function**: take the data, compute something, store it. Two ways to use data that lives elsewhere: **query it on demand** (every request calls the owner), or **subscribe** to its changes and keep a local copy that is read locally. Subscribing turns a network call into a local read, which is faster and keeps working when the owner is down, at the price of staleness and storage (Step 2). A feature lookup from an online service and a locally cached subscribed feature table are the same trade.

### Observing derived state: the write path and the read path

Data goes from a write through the log into derived views (the **write path**: eager, done once per write); a query goes from a user through a view to an answer (the **read path**: lazy, done per read). The boundary between them is a design choice. A search index moves work to the write path (index each document when it is written) so reads are cheap; a scan leaves all the work to the read; a cache of common queries sits between, doing work on first read and reusing it until a write invalidates it (Step 3). The right place depends on the ratio of reads to writes. The same view extends to the client: pushing changes to a browser or app keeps its state a derived view of server state, and a read request can itself be logged as an event, which gives a record of what a decision was based on.

### The end-to-end argument

A request travelling through a client, a network, a load balancer, a server and a database is retried at several layers: TCP suppresses duplicate packets within a connection, a database suppresses a duplicated transaction within a connection, and neither can know that the application repeated the *request* on a fresh connection after a timeout. Each layer's duplicate suppression is valid at its level and insufficient for the whole path. The fix is an **operation id** generated by the end client and carried with the request all the way to the place where the effect is recorded, where a **uniqueness constraint** rejects a second use of the same id. This is the end-to-end argument: the function (apply the request once) can be implemented completely only at the ends. Do not rely on a transport's "exactly-once" label (Step 4).

### Enforcing constraints without distributed transactions

Some constraints, uniqueness of a username, a non-negative balance, need a single decision point. If all requests that touch a given value (the same name, the same account) go through the same partition of a log, one processor decides them in order, and no coordination across partitions is needed (Step 5). A request that touches **several partitions** (a transfer between two accounts in different partitions) is handled without an atomic commit by logging the request once with an id, deriving one event per partition, and having each partition apply its event idempotently by (request id, leg); a crash is repaired by replaying (Step 6). What this gives up is isolation: between the debit and the credit a reader may see the money in neither place.

### Timeliness versus integrity

**Timeliness** means users see an up-to-date state; **integrity** means the data is not corrupt, no contradiction, no lost or duplicated effect. They are different, and the cost of coordination is mostly the cost of timeliness. A derived view that lags but is always a correct prefix of the log is *eventually* timely and never violates integrity; a system that skips coordination for speed and violates a constraint is the opposite (Step 7). Many constraints can be handled by **apologising** afterwards (overbooking a flight, an oversold item compensated or refunded), which is a business decision about the cost of a violation versus the cost of coordination. Coordination-avoiding systems that keep integrity and tolerate stale reads can have better availability and performance.

### Trust, but verify

Systems assume that hardware, software and people mostly do what they should. In practice memory flips bits, disks return corrupted data, bugs write wrong values, and an operator runs the wrong script. Do not trust a check that has never been run. **Audit**: periodically recompute derived data from the source and compare, and restore a backup to confirm it is a backup. With an event log as the source of truth and deterministic derivations, recomputation is a replay. To compare two large tables cheaply and find where they differ, use a **Merkle tree** (hash tree): hash each row, hash pairs of hashes up to a single root; equal roots mean equal data (with overwhelming probability), and differing roots can be followed down the tree to the differing row in a logarithmic number of comparisons (Step 8). Auditing also builds the habit of treating data integrity as something you can demonstrate.

## Build it

Code is in [`src/dataflow_correctness.py`](src/dataflow_correctness.py). Every model is seeded and every number is an illustrative parameter.

### Step 1: a gradual migration between two derived views

One event log of spending events feeds two views of the same feature: the mean spend over the last 7 days (old) and over 30 days (new). We ramp the share of users served from the new view while the log grows, check both views against a from-scratch recomputation at every step, and finally roll back by routing alone.

```python
from dataflow_correctness import FeatureView, batch_value, make_spend_events, route_to_new, serve

log = make_spend_events(600, seed=0)
old, new = FeatureView(7), FeatureView(30)
users = range(20)
for percent, upto in [(0, 150), (10, 300), (50, 450), (100, 600)]:
    old.catch_up(log[:upto])                      # both views consume the same prefix of the log
    new.catch_up(log[:upto])
    today = log[upto - 1][0]
    served = [serve(old, new, u, today, percent) for u in users]
    ok_old = all(old.value(u, today) == batch_value(log[:upto], 7, u, today) for u in users)
    ok_new = all(new.value(u, today) == batch_value(log[:upto], 30, u, today) for u in users)
    print(f"{percent:3d}% to new: {sum(name == 'new' for name, _ in served):2d} of 20 users on new view | log offset {upto} | "
          f"old = batch: {ok_old}, new = batch: {ok_new}")

rolled_back = [serve(old, new, u, today, 0) for u in users]
print("after rollback every user is on the old view:", all(name == "old" for name, _ in rolled_back))
late = FeatureView(30)
late.catch_up(log)                                  # a view added later is built by replaying the log from the start
print("a view built later by replay equals the live one:", all(late.value(u, today) == new.value(u, today) for u in users))
print("users on the new view at 10% are still on it at 50% (the ramp only adds users):", all(route_to_new(u, 50) for u in users if route_to_new(u, 10)))
```

```text
  0% to new:  0 of 20 users on new view | log offset 150 | old = batch: True, new = batch: True
 10% to new:  4 of 20 users on new view | log offset 300 | old = batch: True, new = batch: True
 50% to new: 12 of 20 users on new view | log offset 450 | old = batch: True, new = batch: True
100% to new: 20 of 20 users on new view | log offset 600 | old = batch: True, new = batch: True
after rollback every user is on the old view: True
a view built later by replay equals the live one: True
users on the new view at 10% are still on it at 50% (the ramp only adds users): True
```

Neither view was ever the source of truth; each is a function of a log prefix, so each can be thrown away and rebuilt, and ramping or rolling back is a routing decision. Routing by a hash of the user keeps each user's experience stable at a given percentage.

### Step 2: subscribe or query

A rate service answers in about 20 ms but is down for 15 seconds of a 100-second run. Option A queries it on every request with a 0.5 s timeout. Option B subscribes to its rate-change events (one every 5 s, delivered within 0.5 s) and reads a local table.

```python
from dataflow_correctness import rate_experiment

r = rate_experiment(5000, seed=0)
print(f"A (query per request): {r['a_failed']} failed of 5000, p99 latency {r['a_p99']*1000:.0f} ms")
print(f"B (local subscribed table): {r['b_failed']} failed of 5000, p99 latency {r['b_p99']*1000:.1f} ms")
print(f"B's data was at most {r['b_max_stale']:.2f} s stale (bound: update interval + delivery delay = {r['stale_bound']:.1f} s)")
```

```text
A (query per request): 775 failed of 5000, p99 latency 500 ms
B (local subscribed table): 0 failed of 5000, p99 latency 0.1 ms
B's data was at most 5.45 s stale (bound: update interval + delivery delay = 5.5 s)
```

Querying fails during the outage and when the service is slow, so its p99 sits at the timeout. The local table never fails and costs 0.1 ms, and the price is a staleness bounded by the event interval plus delay. Whether 5 seconds of staleness is acceptable is a product question: for an exchange rate on a report, yes; for a stock count, probably not (Step 7).

### Step 3: where to do the work

A synthetic search workload: each write adds a document drawn from a pool of 300 templates of twelve words each, and popular words are queried more often. We count work units per operation (a document inspected on a scan, a posting written, a lookup) as the number of reads per write varies.

```python
from dataflow_correctness import make_corpus, search_work

corpus = make_corpus(300, seed=0)
print("reads per write | no index (scan) | inverted index | cache of query answers")
for ratio in (0.0005, 0.001, 0.002, 0.1, 1, 10):
    row = [search_work(corpus, ratio, d, seed=0) for d in ("scan", "index", "cache")]
    best = ["scan", "index", "cache"][row.index(min(row))]
    print(f"{ratio:15g} | {row[0]:15.2f} | {row[1]:14.2f} | {row[2]:22.2f}   cheapest: {best}")
```

```text
reads per write | no index (scan) | inverted index | cache of query answers
         0.0005 |            2.17 |           5.24 |                   2.17   cheapest: scan
          0.001 |            4.05 |           5.24 |                   4.05   cheapest: scan
          0.002 |            5.73 |           5.23 |                   5.73   cheapest: index
            0.1 |          146.60 |           4.88 |                 144.47   cheapest: index
              1 |          503.76 |           3.13 |                 399.79   cheapest: index
             10 |          166.47 |           1.38 |                  66.75   cheapest: index
```

When reads are very rare (here roughly fewer than one read per thousand writes), doing nothing at write time is cheapest: a scan almost never runs. Beyond that, the index wins because a read costs one lookup, and a scan's cost grows with the data. The cache avoids repeated scans for popular queries, but every write clears it, so it saves less than the index and only matters when indexing is unaffordable. The boundary moves with the read/write ratio, and a system that measures it can place it on purpose.

### Step 4: end-to-end duplicate suppression

A client sends a transfer of one unit. The server commits it, but the response is dropped with probability `p`, so the client retries. Each retry is a new database transaction, which the database cannot know is a repeat. With request ids, the id is inserted into a table with a primary-key constraint in the same transaction.

```python
from dataflow_correctness import run_transfers

print("response drop prob | no ids: intended -> applied (duplicates) | with ids: applied (duplicates) | attempts")
for p in (0.0, 0.1, 0.3, 0.5):
    a = run_transfers(1000, seed=0, drop_p=p, use_ids=False)
    b = run_transfers(1000, seed=0, drop_p=p, use_ids=True)
    print(f"{p:18.1f} | {a['intended']} -> {a['applied']:5d} ({a['duplicates']:4d})                     | {b['applied']:5d} ({b['duplicates']})                    | {b['attempts']}")
```

```text
response drop prob | no ids: intended -> applied (duplicates) | with ids: applied (duplicates) | attempts
               0.0 | 1000 ->  1000 (   0)                     |  1000 (0)                    | 1000
               0.1 | 1000 ->  1128 ( 128)                     |  1000 (0)                    | 1128
               0.3 | 1000 ->  1412 ( 412)                     |  1000 (0)                    | 1412
               0.5 | 1000 ->  1996 ( 996)                     |  1000 (0)                    | 1996
```

Without ids the number of duplicated transfers grows with the loss rate; with ids it is zero at every rate, at the same number of attempts. The constraint is the whole mechanism: the second insert of an id fails, the transaction rolls back (no balance change) and the server can report success. Notice what did not help: the database's own transactions, which were all valid.

### Step 5: uniqueness through a partitioned log

Username claims are appended to the partition of their name (a hash). One processor per partition reads its partition in order and accepts the first claim for each name. We run the processors under 100 different interleavings, and compare with a design where workers check a shared set and write later.

```python
import random
from dataflow_correctness import claim_check_then_insert, claim_via_log

rng = random.Random(1)
claims = [(i, f"user{i}", f"name{rng.randrange(15)}") for i in range(60)]
names = {c[2] for c in claims}
first = {}
for rid, _u, name in claims:
    first.setdefault(name, rid)                       # the first claim in arrival order, per name

outcomes = [claim_via_log(claims, n_partitions=3, interleave_seed=s) for s in range(100)]
print(f"{len(claims)} claims for {len(names)} names")
by_id = {c[0]: c[2] for c in claims}
print("partitioned log: every interleaving gives exactly one winner per name:", all(set(o) == names and all(by_id[w] == n for n, w in o.items()) for o in outcomes))
print("and the winner is always the first claim in arrival order:", all(o == first for o in outcomes))
racy = [claim_check_then_insert(claims, seed=s) for s in range(100)]
print("check-then-write by several workers: runs with a name accepted twice:", sum(any(len(v) > 1 for v in r.values()) for r in racy), "of 100;",
      "mean extra acceptances per run:", round(sum(sum(len(v) - 1 for v in r.values()) for r in racy) / 100, 2))
```

```text
60 claims for 15 names
partitioned log: every interleaving gives exactly one winner per name: True
and the winner is always the first claim in arrival order: True
check-then-write by several workers: runs with a name accepted twice: 86 of 100; mean extra acceptances per run: 1.27
```

All claims for one name go to one partition, which orders them, so whatever the processors of the *other* partitions are doing is irrelevant. No locks, no distributed transaction. The check-then-write design has no single orderer for a name, and violates uniqueness in most runs. The price of the log design is that the claimant gets the answer asynchronously.

### Step 6: a multi-partition transfer without atomic commit

Eight accounts in three partitions. A request log holds transfers with ids. A router reads each request and appends a debit event to the payer's partition and a credit event to the payee's, as two separate appends; each account processor applies its events once per (request id, leg) and records the id with the balance change in one atomic step. Every actor crashes at random points (15% of its steps) and restarts from its durable offset, with its in-progress step forgotten.

```python
from dataflow_correctness import run_schedule

runs = [run_schedule(seed) for seed in range(200)]
print("schedules:", len(runs), "| total crashes injected:", sum(r["crashes"] for r in runs))
print("all schedules finished:", all(r["finished"] for r in runs))
print("money conserved in every schedule:", all(r["conserved"] for r in runs))
print("every balance equals the crash-free sequential result:", all(r["exact"] for r in runs))
dups = [r["duplicate_events"] for r in runs]
print("schedules in which a crash caused duplicate events to be logged:", sum(d > 0 for d in dups), "| duplicate events in total:", sum(dups))
```

```text
schedules: 200 | total crashes injected: 15803
all schedules finished: True
money conserved in every schedule: True
every balance equals the crash-free sequential result: True
schedules in which a crash caused duplicate events to be logged: 200 | duplicate events in total: 3358
```

The crashes left duplicate events in the partition logs (a crash between the router's two appends, or before its offset commit, makes it derive the request again), and none changed a balance, because applying is keyed by (request id, leg). The transfer is not isolated: a reader between the two events would see the money missing from both accounts for a moment. Integrity is kept; timeliness is eventual.

### Step 7: timeliness versus integrity

Twenty units of stock, one hundred orders. Design L (log): one processor decides each order against the authoritative count; customers see the stock figure as it was `lag` orders ago. Design C (check, then write): each order checks the shown figure, and writes if it is positive.

```python
from dataflow_correctness import oversell_sim

print("lag of the shown figure (orders) | design L: accepted, oversold | design C: accepted, oversold")
for lag in (0, 1, 3, 10, 30):
    r = oversell_sim(100, 20, lag)
    print(f"{lag:32d} | {r['accepted_log']:9d}, {r['oversold_log']:7d}           | {r['accepted_check']:9d}, {r['oversold_check']:7d}")
```

```text
lag of the shown figure (orders) | design L: accepted, oversold | design C: accepted, oversold
                               0 |        20,       0           |        20,       0
                               1 |        20,       0           |        21,       1
                               3 |        20,       0           |        23,       3
                              10 |        20,       0           |        30,      10
                              30 |        20,       0           |        50,      30
```

With a decision-making processor the displayed number may be late, and no order is ever accepted beyond the stock; the only effect of lag is a stale figure, and some customers who see "available" are told "sold out" when their order is decided. With check-then-write, every unit of lag is another oversold unit. If an oversell can be fixed with a refund and an apology and is rare, the second design may be the right business choice; it should be a choice.

### Step 8: a Merkle audit

A table of 1,000 account balances is recomputed from the log, and the stored copy suffers one flipped character (simulated bit rot). We compare the two with Merkle trees.

```python
from dataflow_correctness import find_difference, merkle_levels, rows_from_balances

truth = {f"acct{i:04d}": i * 7 % 1000 for i in range(1000)}         # the recomputation from the log
stored = dict(truth)
stored["acct0617"] += 1                                              # a single corrupted value
a, b = merkle_levels(rows_from_balances(truth)), merkle_levels(rows_from_balances(stored))
print("tree height:", len(a) - 1, "| root hash prefix, recomputed:", a[-1][0].hex()[:12], "| stored:", b[-1][0].hex()[:12])
idx, comparisons = find_difference(a, b)
print(f"differing row found: index {idx} ({rows_from_balances(truth)[idx].decode()} vs {rows_from_balances(stored)[idx].decode()}) after {comparisons} hash comparisons")
print("a linear scan would compare up to", len(truth), "rows")
print("equal data gives equal roots:", find_difference(a, merkle_levels(rows_from_balances(truth))))
```

```text
tree height: 10 | root hash prefix, recomputed: 9d7b0e594b80 | stored: 229731903d5a
differing row found: index 617 (acct0617=319 vs acct0617=320) after 16 hash comparisons
a linear scan would compare up to 1000 rows
equal data gives equal roots: (None, 1)
```

One comparison of the roots says the tables differ; following the differing child at each level finds the row in under twice the tree height of comparisons instead of a thousand. The two parties can be on different machines: they exchange hashes, not rows.

## Use it

The primitives are in the standard library: `hashlib.sha256` for the hashes of Step 8, and SQLite or any database's `PRIMARY KEY`, `UNIQUE` and `CHECK` constraints for the integrity rules of Steps 4 and 6. A reconciliation job is a query: recompute the derived table from the event log and compare. DuckDB can do that directly over a Parquet file of events.

```python
import os, sqlite3, tempfile
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from dataflow_correctness import TransferWorld

reqs = [(i, i % 8, (i * 3 + 1) % 8, 1 + i % 9) for i in range(40) if i % 8 != (i * 3 + 1) % 8]
world = TransferWorld(8, 3, reqs)
while not world.done():
    world.step_router()
    for p in range(3):
        world.step_account(p)
live = list(world.balance)
live[5] += 1                                                         # a bug or a bit flip in the stored view

path = os.path.join(tempfile.mkdtemp(), "requests.parquet")
pq.write_table(pa.table({"rid": [r[0] for r in reqs], "payer": [r[1] for r in reqs], "payee": [r[2] for r in reqs], "amt": [r[3] for r in reqs]}), path)
con = duckdb.connect()
con.execute("CREATE TABLE live AS SELECT * FROM (VALUES " + ",".join(f"({i},{b})" for i, b in enumerate(live)) + ") t(acct, bal)")
bad = con.execute(f"""
    WITH moves AS (SELECT payer AS acct, -amt AS d FROM '{path}' UNION ALL SELECT payee, amt FROM '{path}'),
         truth AS (SELECT acct, 100 + COALESCE(SUM(d), 0) AS bal FROM (SELECT range AS acct FROM range(8)) a LEFT JOIN moves USING (acct) GROUP BY acct)
    SELECT l.acct, l.bal AS live, t.bal AS recomputed FROM live l JOIN truth t USING (acct) WHERE l.bal <> t.bal""").fetchall()
print("reconciliation finds (account, live, recomputed):", bad)

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE stock (item TEXT PRIMARY KEY, units INTEGER CHECK (units >= 0))")
db.execute("INSERT INTO stock VALUES ('widget', 1)")
db.execute("UPDATE stock SET units = units - 1 WHERE item = 'widget'")
try:
    db.execute("UPDATE stock SET units = units - 1 WHERE item = 'widget'")
except sqlite3.IntegrityError as e:
    print("a second sale is refused by the database itself:", e)
```

```text
reconciliation finds (account, live, recomputed): [(5, 96, 95)]
a second sale is refused by the database itself: CHECK constraint failed: units >= 0
```

Constraints turn a rule into something the storage layer enforces for every writer, including the buggy one you have not met yet. In production, "exactly-once" in a message system usually means exactly-once *within* that system's own state; the application-level operation id of Step 4 is still needed for effects outside it. Merkle trees are used by replicated stores for anti-entropy (comparing replicas cheaply), by version-control systems, and by certificate transparency logs; product names and features change, the structure does not.

## Common mistakes

1. **Trusting "exactly-once" without an end-to-end id.** The guarantee holds inside one system; a client retry or a downstream side effect crosses its edge. Carry an operation id from the client to the constraint (Step 4).
2. **Dual writes.** Updating two systems from application code gives them different orders and states ([15.12](../12-architecture-styles/README.md) Step 5). Write once to a log and derive.
3. **Assuming one global order across datacentres.** A total order costs coordination and a leader; decide which events need a common order and keep those in one partition.
4. **Switching a derivation all at once.** Build the new view beside the old, ramp, and keep the old until you are sure; deleting derived data is only safe if the log can rebuild it.
5. **Auditing only backups that have never been restored.** Run the recomputation and compare, regularly, and restore a backup on a schedule to prove it works.
6. **Confusing a lagging view with a violated constraint.** Decide on the authoritative state (one orderer per key), display the stale one, and measure the lag.
7. **Making every constraint synchronous.** Some can be violated and apologised for more cheaply than coordinated; decide per constraint, with numbers.

## Summary

- Derive data from a log: each view is a function of a log prefix, can be rebuilt by replay, and can be migrated gradually by routing, with rollback as a routing change.
- Subscribing to data gives fast, local, outage-proof reads with bounded staleness; querying gives freshness at the price of latency and failures.
- The write path does work eagerly once per write, the read path lazily per read; place the boundary by the read/write ratio.
- Duplicate suppression must be end to end: a client-generated operation id and a uniqueness constraint where the effect is recorded.
- Route every request that must be ordered through one partition of a log: uniqueness needs no distributed transaction, and a multi-partition transfer works with idempotent events keyed by (request id, leg), surviving crashes without an atomic commit.
- Integrity (no corruption, no violated constraint) is separate from timeliness (fresh reads); keep integrity strict and let timeliness be eventual, and apologise for the rare, cheap violations you choose to allow.
- Trust but verify: recompute derived data from the log and compare; a Merkle tree finds the differing row in O(log n) comparisons.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- <a id="references"></a>Kleppmann, M. (2017). *Designing Data-Intensive Applications*, chapter 12. O'Reilly.
- Saltzer, J. H., Reed, D. P. and Clark, D. D. (1984). End-to-end arguments in system design. *ACM Transactions on Computer Systems* 2(4), 277-288.
- Helland, P. (2007). Life beyond distributed transactions: an apostate's opinion. *Proceedings of CIDR 2007*.
- Bailis, P., Fekete, A., Franklin, M. J., Ghodsi, A., Hellerstein, J. M. and Stoica, I. (2014). Coordination avoidance in database systems. *Proceedings of the VLDB Endowment* 8(3), 185-196.
- Merkle, R. C. (1988). A digital signature based on a conventional encryption function. In *Advances in Cryptology: CRYPTO '87*, LNCS 293, 369-378.
- Marz, N. and Warren, J. (2015). *Big Data: Principles and Best Practices of Scalable Real-Time Data Systems*. Manning (the lambda architecture).
- Kreps, J. (2014). Questioning the Lambda Architecture. O'Reilly Radar.
- Lamport, L. (1978). Time, clocks, and the ordering of events in a distributed system. *Communications of the ACM* 21(7), 558-565.
