# 15.7 Transactions and isolation

> Track: **Deep** · Time: ~80 min · Prerequisites: [15.1 Reliable, scalable, maintainable systems](../01-reliability-scalability-maintainability/README.md), [15.5 Replication](../05-replication/README.md), [1.8 SQL and relational databases](../../01-cs-foundations/08-sql-and-databases/README.md)
>
> You will be able to: state what each letter of ACID promises and what it does not, reproduce dirty reads, dirty writes, read skew, lost updates, write skew and phantoms by running every interleaving of small transactions, say which isolation level prevents which anomaly, explain snapshot isolation (MVCC), how it differs from InnoDB-style repeatable read, and serializable snapshot isolation, and test what a real database does.

This chapter accompanies chapter 7 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "Transactions". Text is paraphrased; the simulator and experiments are our own. The simulator is a model: it has no disk, no locks that wait (a blocked write is reported as blocked) and no real concurrency, so that every run is exactly reproducible.

**Origin.** Transactions came out of IBM's System R in the 1970s. The acronym ACID was introduced by Haerder and Reuter in 1983 ([Haerder and Reuter 1983](#references)). Locks on predicates to get serializability are from Eswaran and colleagues (1976) ([Eswaran et al. 1976](#references)). Snapshot isolation and the write skew anomaly were described and named in a critique of the SQL standard's isolation levels by Berenson and colleagues in 1995 ([Berenson et al. 1995](#references)); serializable snapshot isolation is due to Cahill, Röhm and Fekete (2008) ([Cahill et al. 2008](#references)) and was added to PostgreSQL in version 9.1 ([Ports and Grittner 2012](#references)).

## Why this matters

Two jobs in a model registry both check that no model is in the "production" stage and each promote their own; now two models serve traffic. An experiment tracker increments a run counter by reading it, adding one and writing it back from two workers; a count goes missing. A feature pipeline writes a user's feature row and its index entry in two statements and crashes in between. All three are concurrency and failure bugs that tests on a single process never hit, and all three have a known remedy once you know which guarantee you have. The aim of this chapter is to make you able to say, for a given database, "this can happen" or "this cannot".

## Intuition

A **transaction** groups several reads and writes into one logical unit. It either **commits** (all its writes take effect) or **aborts** (none do), so an application can retry safely instead of reasoning about partial failure. Many transactions run at once, and without care they trip over each other:

```mermaid
sequenceDiagram
  participant A as Transaction A
  participant DB as Database (x = 0)
  participant B as Transaction B
  A->>DB: read x (0)
  B->>DB: read x (0)
  A->>DB: write x = 1, commit
  B->>DB: write x = 1, commit
  Note over DB: two increments, but x = 1: a lost update
```

Perfect protection is a database that runs transactions one at a time (**serializable**). It is expensive, so databases offer weaker **isolation levels** that forbid some anomalies and allow others. The practical question is always: which anomaly can my code hit at the level my database actually provides?

## The idea, precisely

### ACID, and what it does not say

- **Atomicity:** if a transaction aborts, its writes are discarded, so you never see half of it. (This is not about concurrency; it is about being able to abort and retry.)
- **Consistency:** the data satisfies the application's invariants (credits equal debits). This is the application's job; the database can only enforce the constraints you declare (unique, foreign key, check). It is a property of the application, not of the database.
- **Isolation:** concurrently running transactions do not interfere; the textbook ideal is that the result is as if they ran one after another (serializability). Real databases usually give less.
- **Durability:** once committed, data is not lost, because it reached non-volatile storage (and often other machines, see [15.5](../05-replication/README.md)). No system can promise it against every failure.

Operations on a single object are usually atomic and isolated by themselves (a write to one row is not seen half-written). A **multi-object transaction** is needed when several objects must change together, such as a row and its index entry, or two accounts.

Retrying an aborted transaction is useful but not free of traps: if the commit succeeded but the confirmation was lost, a retry runs the work twice; if the failure is overload, retries make it worse; if the transaction has side effects outside the database (an email), they happen again. Retry transient errors, with a limit, and make operations idempotent when you can.

### Anomalies

Each anomaly is an interleaving that a stronger level would forbid.

| Anomaly | What goes wrong |
| --- | --- |
| **Dirty read** | A transaction reads a value another transaction has written but not committed; that other transaction may abort, so the reader saw data that never existed. |
| **Dirty write** | A transaction overwrites a value another transaction has written but not committed. Two buyers of one car can end with the listing in one name and the invoice in the other. |
| **Read skew** (non-repeatable read) | A transaction sees part of another's committed change: it reads one account before a transfer and the other after, and the total is wrong. |
| **Lost update** | Two transactions read a value, compute a new one and write it back; the second write overwrites the first without incorporating it. |
| **Write skew** | Two transactions read the same data, then write *different* objects based on what they read; the combined result breaks an invariant neither could break alone. |
| **Phantom** | A write in one transaction changes the result of a search query in another (a row that did not exist appears). It makes write skew possible for conditions like "no booking exists for this room and time", where there is nothing to lock. |

### Isolation levels

- **Read uncommitted:** no protection against dirty reads. (Even this level normally prevents dirty writes.)
- **Read committed:** reads see only committed data (no dirty reads) and writes overwrite only committed data (no dirty writes). Typical implementation: a write takes a row lock held until commit, so a second writer waits; a read does not take a lock, but sees the last committed value while a write is in flight.
- **Repeatable read and snapshot isolation** (products call this repeatable read in PostgreSQL and MySQL/InnoDB, snapshot isolation in SQL Server, and "serializable" in Oracle): each transaction reads from a **consistent snapshot**, the database as it was when the transaction began, so it never sees later commits; this fixes read skew, which matters for long reads such as backups and analytics queries. It is implemented with **multi-version concurrency control (MVCC)**: the database keeps several versions of each object, each labelled with the transaction that created it, and a transaction sees a version only if its creator had committed before the snapshot (not in-progress, not aborted, not later). Readers never block writers and writers never block readers. Snapshot isolation as defined by Berenson et al. (1995) also includes **first-committer-wins**: a transaction whose write targets an object that another transaction changed and committed after the snapshot is aborted. So snapshot isolation as defined prevents lost updates, and it still allows write skew. Some engines sold as repeatable read, InnoDB's among them, give the snapshot reads without first-committer-wins and so can lose updates. We model the two separately: our `repeatable_read` level is the InnoDB-style variant without first-committer-wins, and our `snapshot` level is snapshot isolation as defined.
- **Serializable:** the result is the same as some serial order of the transactions. Three implementations exist: actual serial execution, two-phase locking, and serializable snapshot isolation.

The names are unreliable: the SQL standard's definition of "repeatable read" is ambiguous, and different databases use the same names for different guarantees. Read your database's documentation and test it, as in "Use it".

### Preventing lost updates

1. **Atomic operations** the database performs itself: `UPDATE counters SET value = value + 1 WHERE id = 1`. They take a lock on the row for the whole read-modify-write.
2. **Explicit locking:** `SELECT ... FOR UPDATE` on the rows a transaction will change locks them, so a second transaction waits. Forgetting one lock allows the anomaly.
3. **Automatic detection:** with snapshot isolation the database can notice that a transaction is writing a value that changed after its snapshot and abort it ("first committer wins"); the application retries. DDIA notes that PostgreSQL's repeatable read, Oracle's serializable and SQL Server's snapshot isolation do this, while MySQL/InnoDB's repeatable read does not (as of the book, 2017).
4. **Compare-and-set:** `UPDATE t SET v = new WHERE id = 1 AND v = old`; if the row count is 0, someone else changed it. This can be unsafe if the `WHERE` reads from an old snapshot, so check how your database evaluates it.

### Write skew and phantoms

In write skew the transactions write different rows, so lost-update detection sees no conflict. Two doctors on call: each checks "at least two are on call", then each takes themselves off; zero remain. Fixes: a real serializable level; or locks on all rows the check reads (`FOR UPDATE`), which works when the check reads existing rows; or, when the check is for the *absence* of rows (a booking, a username, a position on a game board), **materialising conflicts**: create a row for every possible slot ahead of time so that there is something to lock or to conflict on. Where possible, a database constraint (a unique index) is the best fix, because the database enforces it atomically.

### Serializability

- **Actual serial execution:** run one transaction at a time on a single thread. It works when each transaction is short and everything is in memory, and the transaction is submitted as one stored procedure (no waiting for a user between statements). Throughput is that of one CPU core unless data is partitioned so transactions touch one partition. Used by systems such as Redis and VoltDB.
- **Two-phase locking (2PL):** readers take a shared lock and writers an exclusive lock, held until commit. Readers block writers and writers block readers, so throughput and latency under contention are poor, and deadlocks occur (the database aborts one). To cover phantoms it uses **predicate locks** (lock all rows matching a condition, including ones not yet inserted), usually approximated by locks on index ranges.
- **Serializable snapshot isolation (SSI):** run on snapshot isolation, but check that the premise of each decision still holds. A transaction acts on what it read; if another transaction committed a write that changes what it read, its premise is outdated, and it is aborted when it tries to commit. It is optimistic: no waiting, aborts instead. It does well when contention is low and read-only queries are common; high contention means many aborts. PostgreSQL's SSI aborts only on a "dangerous structure" of two such dependencies; the simpler check we implement (abort if anything read has changed) never allows a non-serializable result but aborts more transactions than needed.

## Build it

The code is in [`src/transactions_sim.py`](src/transactions_sim.py). A `Database` keeps all versions of every key. A transaction is a Python generator that does one operation, then `yield`s; a **schedule** is the order in which transactions get their turn. A transaction takes its snapshot at its first turn. `all_schedules` enumerates every interleaving, so instead of hoping a race happens we check them all. Five levels are modelled: `read_uncommitted`, `read_committed`, `repeatable_read` (snapshot reads as in InnoDB, with no first-committer-wins), `snapshot` (snapshot isolation as defined by Berenson et al.: repeatable read plus first-committer-wins) and `serializable` (snapshot plus the commit-time check of reads described above). A write to a key another unfinished transaction has written is *blocked* (a real database would wait).

### Step 1: one interleaving, five levels

Two transactions each read a counter, add 1 and write it back. In the interleaving below, A and B both read, A writes and commits, and only then B writes and commits.

```python
from transactions_sim import (LEVELS, Database, all_schedules, anomaly_table, dirty_write_scenario,
                              run_schedule, scenarios, serial_states)


def increment(t, seen):
    value = t.read("x")
    yield
    t.write("x", value + 1)
    yield
    t.commit()


interleaving = [0, 1, 0, 0, 1, 1]                  # A reads, B reads, A writes, A commits, B writes, B commits
print(f"{'isolation level':<18} {'final x':>7}  outcomes (A, B)")
for level in LEVELS:
    r = run_schedule(level, {"x": 0}, [increment, increment], interleaving)
    print(f"{level:<18} {r.state['x']:>7}  {r.outcomes}")
```

```text
isolation level    final x  outcomes (A, B)
read_uncommitted         1  ['committed', 'committed']
read_committed           1  ['committed', 'committed']
repeatable_read          1  ['committed', 'committed']
snapshot                 1  ['committed', 'aborted']
serializable             1  ['committed', 'aborted']
```

Two increments should give 2. Read uncommitted, read committed and repeatable read all end with 1: B computed its new value from a read that A's commit had already made stale, so A's update is lost and both transactions report success. The two levels with first-committer-wins refuse B's write (outcome `aborted`), because x changed after B's snapshot; B would retry, read 1 and write 2. That abort is the database telling the application about the conflict. (With a lock held until commit on *both* the read and the write, as `SELECT ... FOR UPDATE` does, B would have waited for A instead.)

### Step 2: dirty reads and dirty writes

A writer sets `x = 99` and aborts; a reader reads `x`. Count the interleavings (out of 10) in which the reader sees 99.

```python
dirty_read = scenarios()[0]
print(dirty_read.description)
for level in LEVELS:
    bad = sum(dirty_read.is_anomaly(run_schedule(level, dirty_read.initial, dirty_read.programs, s))
              for s in all_schedules(dirty_read.steps))
    print(f"  {level:<18} reader saw the aborted 99 in {bad} of {len(list(all_schedules(dirty_read.steps)))} interleavings")

car = dirty_write_scenario()
print()
print(car.description)
for protected in (False, True):
    bad = sum(car.is_anomaly(run_schedule("read_committed", car.initial, car.programs, s, prevent_dirty_writes=protected))
              for s in all_schedules(car.steps))
    print(f"  dirty-write protection {'on ' if protected else 'off'}: listing and invoice disagree in {bad} of "
          f"{len(list(all_schedules(car.steps)))} interleavings")
```

```text
a reader sees a write that is later rolled back
  read_uncommitted   reader saw the aborted 99 in 3 of 10 interleavings
  read_committed     reader saw the aborted 99 in 0 of 10 interleavings
  repeatable_read    reader saw the aborted 99 in 0 of 10 interleavings
  snapshot           reader saw the aborted 99 in 0 of 10 interleavings
  serializable       reader saw the aborted 99 in 0 of 10 interleavings

two buyers of one car interleave: the listing goes to one, the invoice to the other
  dirty-write protection off: listing and invoice disagree in 6 of 20 interleavings
  dirty-write protection on : listing and invoice disagree in 0 of 20 interleavings
```

Only read uncommitted allows the dirty read. Without a lock on written rows, interleaved writes to two objects can leave them out of step; the lock removes that (the second writer waits).

### Step 3: read skew

Alice has two accounts with 500 each. A transfer moves 100 from one to the other (two writes, then commit), while an audit reads both. Interleaving: the audit reads `a`, then the whole transfer runs, then the audit reads `b`.

```python
skew = scenarios()[1]
interleaving = [1, 0, 0, 0, 1, 1]
for level in ["read_committed", "repeatable_read"]:
    r = run_schedule(level, skew.initial, skew.programs, interleaving)
    a, b = r.seen[1]["a"], r.seen[1]["b"]
    print(f"{level:<15} audit read a = {a}, b = {b}, total = {a + b} (true total 1000)")
```

```text
read_committed  audit read a = 500, b = 600, total = 1100 (true total 1000)
repeatable_read audit read a = 500, b = 500, total = 1000 (true total 1000)
```

Under read committed each read is of committed data, yet the two together are inconsistent, because the transfer committed in between. A snapshot gives both reads the same moment. This matters most for long-running reads such as backups and analytics queries, which should see a consistent state.

### Step 4: lost updates, atomic updates

The same increments done with an atomic update (`t.update` takes the lock first, then reads the latest committed value):

```python
def atomic_increment(t, seen):
    t.update("x", lambda v: v + 1)
    yield
    t.commit()

for level in LEVELS:
    results = [run_schedule(level, {"x": 0}, [atomic_increment, atomic_increment], s) for s in all_schedules([2, 2])]
    wrong = sum(r.outcomes.count("committed") != r.state["x"] for r in results)
    print(f"{level:<18} x differs from the number of commits in {wrong} of {len(results)} interleavings")
```

```text
read_uncommitted   x differs from the number of commits in 0 of 6 interleavings
read_committed     x differs from the number of commits in 0 of 6 interleavings
repeatable_read    x differs from the number of commits in 0 of 6 interleavings
snapshot           x differs from the number of commits in 0 of 6 interleavings
serializable       x differs from the number of commits in 0 of 6 interleavings
```

An atomic operation never loses an update at any level, because the read and the write happen under one lock. The loss in Step 1 is due to the read being separate from the write.

### Step 5: write skew and phantoms

The on-call scenario: two doctors are on call; each runs "if at least two are on call, go off call".

```python
sc = scenarios()[4]
interleaving = [0, 1, 0, 1, 0, 1]
for level in ["snapshot", "serializable"]:
    r = run_schedule(level, sc.initial, sc.programs, interleaving)
    print(f"{level:<13} final {r.state}  outcomes {r.outcomes}  nobody on call: {sc.is_anomaly(r)}")
```

```text
snapshot      final {'alice': 'off', 'bob': 'off'}  outcomes ['committed', 'committed']  nobody on call: True
serializable  final {'alice': 'off', 'bob': 'on'}  outcomes ['committed', 'aborted']  nobody on call: False
```

Under snapshot isolation both doctors see two on call, each writes a different row, no write-write conflict exists, and both commit: the invariant "at least one on call" breaks. Under the serializable level the second commit fails because what it read (a count of on-call doctors) changed. The room booking scenario is the same bug with an *absent* row (no booking exists, then two are inserted): a phantom. In the next step you can see both.

### Step 6: the whole table

For each anomaly and each level: in how many of all interleavings does the anomaly occur?

```python
table = anomaly_table()
short = {"read_uncommitted": "RU", "read_committed": "RC", "repeatable_read": "RR", "snapshot": "SI", "serializable": "SER"}
print(f"{'anomaly':<28}" + "".join(f"{short[l]:>10}" for l in LEVELS) + "   (interleavings with the anomaly / total)")
for name, row in table.items():
    print(f"{name:<28}" + "".join(f"{row[l][0]:>6}/{row[l][1]:<3}" for l in LEVELS))
```

```text
anomaly                             RU        RC        RR        SI       SER   (interleavings with the anomaly / total)
dirty read                       3/10      0/10      0/10      0/10      0/10 
read skew                        6/20      3/20      0/20      0/20      0/20 
lost update                      4/20      6/20      6/20      0/20      0/20 
lost update, atomic UPDATE       0/6       0/6       0/6       0/6       0/6  
write skew                      12/20     18/20     18/20     18/20      0/20 
phantom (double booking)        12/20     18/20     18/20     18/20      0/20 
```

Reading down each column (RR is repeatable read without first-committer-wins, SI is snapshot isolation as defined): read committed removes dirty reads; repeatable read also removes read skew; lost updates need first-committer-wins, which snapshot isolation has by definition (or atomic operations); only the serializable level removes write skew and phantoms. Repeatable read loses updates here, which is why you must check whether your database's "repeatable read" detects them. (The dirty write case is handled in Step 2: it needs the lock that every level normally has.)

### Step 7: is it really serializable?

"No anomaly in my six tests" is not a proof. The definition: the final state must equal the result of running the transactions that committed one after another in some order. We check that for every interleaving of every scenario.

```python
def non_serializable(level, scenario):
    bad = 0
    for schedule in all_schedules(scenario.steps):
        result = run_schedule(level, scenario.initial, scenario.programs, schedule)
        committed = [i for i, o in enumerate(result.outcomes) if o == "committed"]
        bad += result.state not in serial_states(level, scenario.initial, scenario.programs, committed)
    return bad

print(f"{'scenario':<28}" + "".join(f"{short[l]:>8}" for l in ["read_committed", "repeatable_read", "snapshot", "serializable"]))
for sc in scenarios():
    print(f"{sc.name:<28}" + "".join(f"{non_serializable(l, sc):>8}" for l in ["read_committed", "repeatable_read", "snapshot", "serializable"]))
```

```text
scenario                          RC      RR      SI     SER
dirty read                         0       0       0       0
read skew                          0       0       0       0
lost update                        6       6       0       0
lost update, atomic UPDATE         0       0       0       0
write skew                        18      18      18       0
phantom (double booking)          18      18      18       0
```

This check compares final states only, so it cannot see a read-only anomaly such as the audit's wrong total in Step 3 (the read skew row shows zeros). The serializable column is all zeros: across every interleaving of every scenario, every outcome is one a serial execution could produce. The other columns count the interleavings that no serial order explains. Snapshot isolation, first-committer-wins included, is not serializable (write skew and phantom).

### Step 8: what serializability costs

SSI waits for nothing but aborts. Four transactions each read two random keys and write one, interleaved randomly, over 300 trials. The numbers are the fraction of transactions that did not commit.

```python
from transactions_sim import abort_rate

print(f"{'keys':>6} {'read committed':>15} {'snapshot':>13} {'serializable':>13}")
for n_keys in [3, 20, 200]:
    rates = [abort_rate(level, 4, n_keys, 300, seed=1) for level in ["read_committed", "snapshot", "serializable"]]
    print(f"{n_keys:>6} " + " ".join(f"{r:>{w}.1%}" for r, w in zip(rates, [15, 13, 13])))
```

```text
  keys  read committed      snapshot  serializable
     3           24.0%         38.6%         58.9%
    20            3.8%          6.8%         18.8%
   200            0.6%          0.8%          2.4%
```

With few keys (high contention) many transactions are blocked or aborted at every level, and the serializable level the most, because it also aborts when something merely *read* changed. With many keys the cost is small. This is the trade: serializable snapshot isolation is cheap when conflicts are rare and expensive when they are common; two-phase locking would instead make the transactions wait. The "blocked" transactions would in a real database wait and then proceed, so the read committed and snapshot columns overstate real aborts; compare the columns with each other, not with a real system.

## Use it

Two real engines in the standard environment let you test the claims. SQLite in write-ahead-log mode gives each reader a snapshot and allows one writer; DuckDB uses MVCC with optimistic concurrency ([SQLite documentation](#references), [DuckDB documentation](#references)). We run the doctors scenario on both.

```python
import os
import sqlite3
import tempfile

import duckdb

path = os.path.join(tempfile.mkdtemp(), "doctors.db")
setup = sqlite3.connect(path, isolation_level=None)
setup.execute("PRAGMA journal_mode=WAL")
setup.execute("CREATE TABLE doctor (name TEXT PRIMARY KEY, on_call INTEGER)")
setup.execute("INSERT INTO doctor VALUES ('alice', 1), ('bob', 1)")
a, b = (sqlite3.connect(path, timeout=0, isolation_level=None) for _ in range(2))
a.execute("BEGIN")
b.execute("BEGIN")
print("SQLite: both see", a.execute("SELECT SUM(on_call) FROM doctor").fetchone()[0], "and",
      b.execute("SELECT SUM(on_call) FROM doctor").fetchone()[0], "doctors on call")
a.execute("UPDATE doctor SET on_call = 0 WHERE name = 'alice'")
a.execute("COMMIT")
try:
    b.execute("UPDATE doctor SET on_call = 0 WHERE name = 'bob'")
    print("SQLite: second doctor also went off call")
except sqlite3.OperationalError as e:
    print("SQLite: second write refused:", e)
b.execute("ROLLBACK")
print("SQLite final:", setup.execute("SELECT name, on_call FROM doctor ORDER BY name").fetchall())

con = duckdb.connect()
con.execute("CREATE TABLE doctor (name VARCHAR, on_call INTEGER)")
con.execute("INSERT INTO doctor VALUES ('alice', 1), ('bob', 1)")
c1, c2 = con.cursor(), con.cursor()
c1.execute("BEGIN")
c2.execute("BEGIN")
c1.execute("UPDATE doctor SET on_call = 0 WHERE name = 'alice'")
c2.execute("UPDATE doctor SET on_call = 0 WHERE name = 'bob'")
c1.execute("COMMIT")
c2.execute("COMMIT")
print("DuckDB final:", con.execute("SELECT name, on_call FROM doctor ORDER BY name").fetchall())
```

```text
SQLite: both see 2 and 2 doctors on call
SQLite: second write refused: database is locked
SQLite final: [('alice', 0), ('bob', 1)]
DuckDB final: [('alice', 0), ('bob', 0)]
```

SQLite refused the second write (the message text can vary between versions): its transaction began on a snapshot that is no longer current, and it cannot write on top of a stale snapshot, which here also prevents write skew (SQLite effectively serialises writers). DuckDB gave snapshot isolation: both transactions committed, and nobody is on call, exactly the anomaly of Step 5. Same SQL, two engines, two different guarantees: test, do not assume. DuckDB does detect two transactions changing the *same* row:

```python
con.execute("CREATE TABLE counter (x INTEGER)")
con.execute("INSERT INTO counter VALUES (0)")
c1, c2 = con.cursor(), con.cursor()
c1.execute("BEGIN")
c2.execute("BEGIN")
c1.execute("UPDATE counter SET x = x + 1")
try:
    c2.execute("UPDATE counter SET x = x + 1")
    print("second increment succeeded")
except duckdb.TransactionException as e:
    print("DuckDB refused the second increment:", "conflict" in str(e).lower())
c1.execute("COMMIT")
c2.execute("ROLLBACK")
print("counter =", con.execute("SELECT x FROM counter").fetchone()[0])
```

```text
DuckDB refused the second increment: True
counter = 1
```

For the model-registry promotion from the introduction, the best fix is not a stronger isolation level but a constraint the database enforces atomically: at most one production model per name.

```python
db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE model (name TEXT, version INTEGER, stage TEXT)")
db.execute("CREATE UNIQUE INDEX one_production ON model(name) WHERE stage = 'production'")
db.executemany("INSERT INTO model VALUES ('ranker', ?, 'staging')", [(1,), (2,)])
db.execute("UPDATE model SET stage = 'production' WHERE name = 'ranker' AND version = 1")
try:
    db.execute("UPDATE model SET stage = 'production' WHERE name = 'ranker' AND version = 2")
except sqlite3.IntegrityError as e:
    print("second promotion refused:", e)
print(db.execute("SELECT version, stage FROM model ORDER BY version").fetchall())
```

```text
second promotion refused: UNIQUE constraint failed: model.name
[(1, 'production'), (2, 'staging')]
```

A compare-and-set is the other common tool: `UPDATE ... WHERE stage = 'staging'` and check the row count. Whatever you use, a check followed by a write in separate statements is a race unless the database is serializable or a constraint or lock covers it.

## Common mistakes

- **Assuming "repeatable read" or "serializable" means the same everywhere.** DuckDB, PostgreSQL, MySQL, Oracle and SQLite differ (Use it). Read the documentation and run the doctors test.
- **Read-modify-write in application code.** `SELECT` then `UPDATE value = old + 1` loses updates at read committed and at InnoDB-style repeatable read (snapshot reads without first-committer-wins). Use an atomic update, a lock, compare-and-set or a level that detects it.
- **Checking a condition, then writing, in two steps.** "If no booking exists, insert one" is write skew. Use a unique constraint, materialise the conflict, or serializable isolation.
- **Retrying without limits or idempotence.** Retries multiply load under overload and repeat side effects. Bound them, back off, and keep side effects outside the transaction or idempotent.
- **Long transactions.** A snapshot held open keeps old versions alive, and locks held for a long time block others. Keep them short and do not wait for a user inside one.
- **Believing a single-statement query is always atomic across rows.** Atomicity of a single object is guaranteed; in lock-based implementations of read committed a single statement that reads many rows can see a mix, while MVCC engines (PostgreSQL, Oracle, InnoDB) give each statement its own snapshot.

## Summary

- A transaction makes several operations all-or-nothing and lets applications retry. ACID: atomicity (abort discards), consistency (application invariants), isolation (concurrency), durability (survives crashes).
- Anomalies: dirty read, dirty write, read skew, lost update, write skew, phantom. Read committed stops the first two; repeatable read (MVCC snapshots) also read skew; lost updates need atomic operations, locks, compare-and-set or automatic detection, which snapshot isolation as defined includes (first-committer-wins) and InnoDB's repeatable read lacks; write skew and phantoms need serializability, locks on the premise rows, materialised conflicts, or a constraint.
- Serializability is implemented by actual serial execution (one thread, stored procedures), two-phase locking (pessimistic, readers and writers block each other), or serializable snapshot isolation (optimistic: check that what each transaction read is still true at commit; aborts under contention).
- Exhaustively running every interleaving of tiny transactions is a practical way to test a concurrency claim: in our table only the serializable level has no anomaly in any of them.
- Real engines differ: SQLite refused the second doctor's write, DuckDB allowed the skew. Test your database.
- ML link: model registry promotions, experiment counters, feature and index writes, and exactly-once logging all depend on these guarantees (see [15.10 Stream processing](../10-stream-processing/README.md) for exactly-once and [14.2 Data and model versioning](../../14-ml-production/02-data-and-model-versioning/README.md)). Distributed transactions across several machines (two-phase commit) are covered in [15.8 Consistency and consensus](../08-consistency-and-consensus/README.md).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapter 7, "Transactions".
- Haerder, T., Reuter, A. (1983). Principles of transaction-oriented database recovery. *ACM Computing Surveys*, 15(4), 287-317. https://doi.org/10.1145/289.291
- Eswaran, K. P., Gray, J. N., Lorie, R. A., Traiger, I. L. (1976). The notions of consistency and predicate locks in a database system. *Communications of the ACM*, 19(11), 624-633.
- Berenson, H., Bernstein, P., Gray, J., Melton, J., O'Neil, E., O'Neil, P. (1995). A critique of ANSI SQL isolation levels. *Proceedings of the ACM SIGMOD International Conference on Management of Data*, 1-10.
- Cahill, M. J., Röhm, U., Fekete, A. D. (2008). Serializable isolation for snapshot databases. *Proceedings of the ACM SIGMOD International Conference on Management of Data*, 729-738.
- Ports, D. R. K., Grittner, K. (2012). Serializable snapshot isolation in PostgreSQL. *Proceedings of the VLDB Endowment*, 5(12), 1850-1861.
- SQLite documentation. Write-ahead logging and isolation. https://www.sqlite.org/isolation.html
- DuckDB documentation. Concurrency. https://duckdb.org/docs/stable/connect/concurrency
