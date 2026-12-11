# 15.5 Replication

> Track: **Core** · Time: ~90 min · Prerequisites: [15.1 Reliable, scalable, maintainable systems](../01-reliability-scalability-maintainability/README.md), [3.1 Probability basics](../../03-probability-and-statistics/01-probability-basics/README.md), [1.8 SQL and relational databases](../../01-cs-foundations/08-sql-and-databases/README.md)
>
> You will be able to: explain single-leader, multi-leader and leaderless replication and when each fits, simulate replication lag and the read-your-writes and monotonic-reads anomalies it causes, count the writes lost in a failover, prove when quorums overlap, and use version numbers and version vectors to tell overwrites from concurrent writes.

This chapter accompanies chapter 5 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "Replication". It is a Core chapter: the Deep chapters on storage engines, encoding and transactions (15.2 to 15.4, 15.7) are not needed. Text is paraphrased; the simulations are our own.

**Origin.** Session guarantees such as read-your-writes and monotonic reads were defined by Terry and colleagues for the Bayou project ([Terry et al. 1994](#references)). Version vectors come from Parker and colleagues' work on detecting conflicting copies of files ([Parker et al. 1983](#references)), building on Lamport's happens-before relation ([Lamport 1978](#references)). Leaderless replication with tunable quorums was popularised by Amazon's Dynamo ([DeCandia et al. 2007](#references)).

## Why this matters

A user switches off "show me sports" in your app's settings, and the next page still recommends football. The preference was written to the primary database; the recommender read the user's profile from a replica a second behind. Nothing crashed and no test failed, because the tests ran against one database. Every ML system that serves predictions from an online feature store, reads a model registry from several regions, or logs predictions and labels to a replicated store meets these effects. Knowing which guarantee you need, and which your store actually gives, is the difference between "eventually it works" and a design you can defend.

## Intuition

**Replication** means keeping a copy of the same data on several machines (nodes) connected by a network. Each copy is a **replica**. You replicate to

- keep working when a machine dies (availability, 15.1),
- put data near users (lower latency across continents),
- spread read load over many machines (read throughput).

If the data never changed, replication would be copying files once. All the difficulty is in **changes**. There are three families of algorithms:

```mermaid
flowchart TB
  subgraph Single-leader
    C1[Clients] -->|writes| L[Leader]
    L -->|replication log| F1[Follower]
    L -->|replication log| F2[Follower]
    C1 -.->|reads| F1
  end
  subgraph Multi-leader
    LA[Leader, datacenter A] <-->|async| LB[Leader, datacenter B]
  end
  subgraph Leaderless
    C3[Client] -->|write to all| N1[Node 1]
    C3 --> N2[Node 2]
    C3 --> N3[Node 3]
  end
```

- **Single-leader:** one replica, the leader, accepts writes and streams them to followers in a log. Reads can go to any replica. Used by PostgreSQL, MySQL, MongoDB, Kafka and many others.
- **Multi-leader:** several replicas accept writes (for example one per datacenter) and exchange them. Writes conflict when two leaders change the same data.
- **Leaderless:** clients write to several replicas and read from several replicas, and a quorum rule decides success (Dynamo, Cassandra, Riak).

## The idea, precisely

### Single-leader replication

Writes go to the leader, which writes them locally and sends each change to every follower as part of a **replication log**. Followers apply changes in the same order as the leader.

**Synchronous or asynchronous.** With synchronous replication the leader waits until a follower confirms before telling the client the write succeeded: the follower is guaranteed up to date, but if it stalls, all writes stall. With asynchronous replication the leader does not wait: writes are fast and survive follower outages, but a write the leader confirmed can be lost if the leader dies before sending it. A common middle way, **semi-synchronous**, keeps exactly one follower synchronous and the rest asynchronous, so at least two nodes always have every confirmed write.

**Adding a follower** without stopping writes: take a consistent snapshot of the leader, note its exact position in the replication log (PostgreSQL calls it the log sequence number), copy the snapshot, then have the follower request and apply every change after that position.

**Outages.** A follower that crashed reconnects and asks for the changes after the last position it applied (**catch-up recovery**). A leader that crashes needs **failover**: detect the failure (usually by timeout), choose a new leader (the most up-to-date follower is best), and reconfigure clients and other followers. Failover goes wrong in well-known ways:

- With asynchronous replication, the new leader may lack the old leader's last writes. They are usually discarded, breaking durability. At GitHub in 2012 an out-of-date MySQL follower was promoted; it reused auto-increment primary keys the old leader had already handed out, and since those keys were also used in a Redis store, some private data was shown to the wrong users ([Newland 2012](#references), via DDIA).
- **Split brain:** two nodes both believe they are leader and both accept writes. Systems guard against it by fencing (shutting one down).
- **Timeout choice:** too long and recovery is slow; too short and a load spike triggers needless failovers that make the load worse.

**Replication log formats.**

| Method | What is sent | Pitfall |
| --- | --- | --- |
| Statement-based | the SQL statement (`UPDATE ... SET x = random()`) | nondeterministic functions (`NOW()`, `RAND()`), auto-increment and side effects give different results on each replica |
| Write-ahead log shipping | the storage engine's low-level log of byte changes | tied to one storage format, so leader and followers usually need the same software version |
| Logical (row-based) log | the new value of each changed row | none of the above; also easy for other systems to consume (change data capture, 15.10) |
| Trigger-based | application code run by database triggers | flexible but slower and more bug-prone |

### Problems with replication lag

Reading from asynchronous followers scales reads, but a follower may be behind. If you stop writing, followers eventually catch up: **eventual consistency**. "Eventually" has no bound; lag is usually under a second and can be minutes when a follower is overloaded. Three anomalies matter, each with a named guarantee that prevents it:

| Guarantee | Anomaly it prevents | Typical fix |
| --- | --- | --- |
| **Read-your-writes** (read-after-write) | you submit something, reload, and it is gone | read data the user may have changed from the leader; or remember the log position of the user's last write and only read from replicas that have applied it |
| **Monotonic reads** | you see a comment, reload, and it has vanished (second read hit a staler replica) | each user always reads from the same replica (for example, chosen by hashing the user id) |
| **Consistent prefix reads** | you see an answer before the question it answers | causally related writes go to the same partition, or track causal dependencies |

Read-your-writes concerns one user's own writes; monotonic reads concerns not going back in time; consistent prefix concerns ordering across writers. None of them is linearizability, the strong guarantee of chapter 15.8; they are cheaper and often enough.

**Designing for lag.** Plan for the worst case, not the average. If the system works well while a follower is a fraction of a second behind but would be wrong at five minutes, then five minutes is the case you must test (for example by delaying a follower on purpose), and you should decide which guarantee from the table the application needs. Transactions exist partly so that applications need not reason about this: a transaction gives a stronger promise and the database handles the details. Many distributed stores dropped transactions for performance and availability and moved that reasoning into application code, which is harder to get right. Two further points:

- **Cross-device read-your-writes.** If a user edits on a laptop and reads on a phone, "remember the time of the user's last write" must be kept in one central place, since the devices cannot see each other's memory. If replicas live in several datacenters, also route all of one user's devices to the same datacenter, so the guarantee is checked against replicas that can be compared.
- **Monitoring staleness.** With a leader, the lag of a follower is measurable: the leader's log position minus the follower's, both numbers from the same log (in time units, by converting positions with the write times). In a leaderless system there is no single write order and so no position to subtract; staleness can only be bounded by modelling (Bailis et al. 2012 estimate it from the quorum settings and measured latencies). Because "eventual" has no bound, treat lag as a metric with an alert.

### Multi-leader replication

Multi-leader setups make sense with several datacenters (each has its own leader, writes stay local and replicate across asynchronously), with clients that work offline (each phone is a "leader" that syncs later), and with collaborative editing. The price is **write conflicts**: two leaders accept different changes to the same record. Options are to avoid them (route all writes for one record to the same leader), to converge deterministically (**last write wins**, LWW: keep the write with the highest timestamp and silently drop the others, which loses data), to keep all values and let the application or the user merge them, or to use data types that merge automatically (CRDTs). Leaders forward changes along a topology (all-to-all, circular or star); in all but all-to-all, one failed node can block the flow, and in all-to-all, changes can arrive out of order.

### Handling write conflicts

A conflict exists when two writes were concurrent and they cannot both stand. The options, from least to most work:

1. **Avoid them.** Route every write to one record through the same leader (for example, each user's home datacenter). It breaks down when that datacenter fails or the user moves.
2. **Converge to a deterministic result.** Every replica must pick the same winner whatever order the writes arrive in. Ways to do that: give each write a unique id (a timestamp, a random number, a hash) and keep the highest (**last write wins**, which loses the others); give each replica an id and let a higher-numbered replica's write win (also loses data); merge the values (for example sort and concatenate them); or record the conflict in a structure and resolve it later.
3. **Resolve with application code.** Either **on write** (the database calls a handler when it detects a conflict in its replication log; the handler runs in the background and cannot ask the user) or **on read** (the database keeps all siblings and returns them, and the application merges them, perhaps asking the user, and writes the result back).

**What is a conflict?** The obvious case is two writes to the same key. Others are subtler: two bookings for the same meeting room, each accepted by a different leader, conflict although they wrote different rows, because an invariant ("one booking per room per slot") is violated. Whether that is detected at all depends on whether the replication scheme can express the invariant, which is why many designs prefer a single leader for data with constraints ([15.7](../07-transactions/README.md) on write skew).

**Automatic merging with CRDTs.** A **conflict-free replicated data type** (CRDT) is a data type designed so that replicas merge by construction, with no conflict handler needed ([Shapiro et al. 2011](#references)). The state-based version needs a `merge` that is **commutative** (a ⊔ b = b ⊔ a), **associative** ((a ⊔ b) ⊔ c = a ⊔ (b ⊔ c)) and **idempotent** (a ⊔ a = a): it is the join of a semilattice. Then replicas that have received the same updates, in any order, any number of times, hold the same state. Examples: a **G-Counter** (one slot per replica, merge takes the maximum per slot), a **PN-Counter** (two G-Counters, one counting up and one down), and the **observed-remove set** (OR-Set), where each add gets a unique tag and a remove deletes only the tags it has observed, so that an add the remover has not seen survives. Riak 2.0 shipped CRDT data types. A related approach for collaborative text editing is **operational transformation**, used by Google Docs-style editors, in which concurrent edits are rewritten against each other so that they apply in either order; CRDTs for text are an alternative. Step 8 builds three of these and tests the laws.

### Leaderless replication and quorums

In a leaderless system with **n** replicas, a write is sent to all n and counts as successful when **w** replicas acknowledge it; a read is sent to replicas and counts when **r** answer. Each value carries a version number, and the reader takes the newest.

**Quorum condition.** If w + r > n, every set of w replicas and every set of r replicas share at least one replica, so a read sees at least one copy of the latest successful write. Proof: if a write set W (|W| = w) and a read set R (|R| = r) were disjoint, together they would contain w + r > n distinct replicas, but there are only n. Conversely if w + r ≤ n you can pick R among the n − w replicas outside W. A common choice is n odd with w = r = (n + 1)/2. Writes tolerate n − w unavailable replicas and reads tolerate n − r: n = 3, w = r = 2 tolerates one; n = 5, w = r = 3 tolerates two.

If the r replicas are picked at random and the write reached a random set of w, a read misses the latest write with probability

```text
P(stale) = C(n − w, r) / C(n, r)
```

(choose all r from the n − w replicas without the write), which is 0 exactly when r > n − w, the quorum condition again.

Quorums are not a full guarantee. Stale reads remain possible with **sloppy quorums** (when the usual replicas are unreachable, the write is accepted by other nodes and handed back later, **hinted handoff**), with concurrent writes resolved by LWW and skewed clocks, with a write that succeeded on fewer than w replicas (it is not rolled back on the ones it reached), and when a replica holding a new value fails and is restored from a stale one.

**Repairing stale replicas.** **Read repair:** when a read sees an old version on some replica, it writes the newest value back to it. **Anti-entropy:** a background process compares replicas and copies missing data. Read repair alone never fixes values that are rarely read.

### Concurrent writes, happens-before, version vectors

Operation A **happens before** B if B knows about A, depends on it, or builds on it. Two operations are **concurrent** if neither happens before the other, whatever the wall-clock times. If A happened before B, B may overwrite A. If they are concurrent, there is a conflict, and silently keeping only one (LWW) loses a write.

DDIA's algorithm for one replica: the server keeps a version number per key and increments it on every write. A read returns all current values (**siblings**) and the version. A write must send back the version it read, and a value that merges everything it read; the server then drops all values with that version or lower and keeps the higher ones, which were concurrent.

With several replicas accepting writes, one counter is not enough. Each replica keeps its own counter per key, and a value carries the set of counters it has seen, a **version vector** such as {A: 2, B: 1}. Compare two vectors entry by entry: if every entry of x is ≤ the matching entry of y, x happened before (or equals) y; if neither dominates, they are concurrent and both must be kept as siblings. Merging takes the elementwise maximum.

## Build it

The code is in [`src/replication_sim.py`](src/replication_sim.py) (Steps 1 to 7) and [`src/crdt_sim.py`](src/crdt_sim.py) (Step 8).

### Step 1: replication lag and session guarantees

A leader and three asynchronous followers that lag 0.05 s, 0.3 s and 2 s behind. Each of 2,000 users updates their profile, then reads it back twice, each read after a random pause of about half a second. We count reads that miss the user's own write (read-your-writes violations) and second reads that are older than the first (monotonic-read violations) under four routing strategies.

```python
import itertools

import numpy as np

from replication_sim import (LEADER, LeaderFollower, LeaderlessStore, MultiLeaderRegister,
                             VersionedKeyStore, failover_loss, lww, prefix_violations,
                             quorums_always_overlap, run_sessions, stale_read_probability,
                             vv_compare, vv_merge)

print(f"{'strategy':<11} {'RYW violations':>14} {'monotonic':>10} {'reads on leader':>16}")
for strategy in ["random", "sticky", "min_offset", "leader"]:
    cluster = LeaderFollower(lags=[0.05, 0.3, 2.0])
    r = run_sessions(cluster, 2000, strategy, np.random.default_rng(0))
    print(f"{strategy:<11} {r['ryw_violation_rate']:>14.1%} {r['monotonic_violation_rate']:>10.1%} "
          f"{r['leader_read_share']:>16.1%}")
```

Expected output:

```text
strategy    RYW violations  monotonic  reads on leader
random               42.2%      14.1%             0.0%
sticky               43.4%       0.0%             0.0%
min_offset            0.0%       0.0%             4.5%
leader                0.0%       0.0%           100.0%
```

Reading from a random follower breaks both guarantees. Sticky routing fixes monotonic reads (a single replica never goes back in time) but not read-your-writes. Remembering the log offset of your last write and skipping replicas that have not reached it fixes both, while sending only 4.5% of reads to the leader. Reading everything from the leader also fixes both, but then followers do no read work at all. The violation rates here are high because one follower lags 2 s and users reread within about a second; the point is which strategy removes which anomaly.

### Step 2: what a failover loses

The leader takes a write every 10 ms and crashes at t = 9.995 s, after 1,000 writes. How many confirmed writes are lost depends on which follower is promoted.

```python
cluster = LeaderFollower(lags=[0.05, 0.3, 2.0])
for i in range(1000):
    cluster.write(i * 0.01, f"pred{i}", i)
for f, lag in enumerate(cluster.lags):
    print(f"promote follower {f} (lag {lag} s): {failover_loss(cluster, 9.995, f):>3} writes lost")
semi_sync = LeaderFollower(lags=[0.0, 0.3, 2.0])
for i in range(1000):
    semi_sync.write(i * 0.01, f"pred{i}", i)
print(f"semi-synchronous follower promoted: {failover_loss(semi_sync, 9.995, 0)} writes lost")
```

Expected output:

```text
promote follower 0 (lag 0.05 s):   5 writes lost
promote follower 1 (lag 0.3 s):  30 writes lost
promote follower 2 (lag 2.0 s): 200 writes lost
semi-synchronous follower promoted: 0 writes lost
```

Lost writes ≈ write rate × lag of the promoted follower. If those writes were logged predictions that a training job later joins with labels, the training set silently loses its most recent rows.

### Step 3: quorums, exhaustively

Check every write set against every read set for small clusters and compare with w + r > n.

```python
mismatches = 0
for n in range(1, 8):
    for w in range(1, n + 1):
        for r in range(1, n + 1):
            mismatches += quorums_always_overlap(n, w, r) != (w + r > n)
print("configurations checked:", sum(n * n for n in range(1, 8)), " mismatches:", mismatches)
for n, w, r in [(3, 2, 2), (3, 1, 1), (3, 3, 1), (5, 3, 3), (5, 2, 2)]:
    print(f"n={n} w={w} r={r}: overlap={quorums_always_overlap(n, w, r)!s:<5} "
          f"P(stale)={stale_read_probability(n, w, r):.3f}  "
          f"tolerates {n - w} down for writes, {n - r} for reads")
```

Expected output:

```text
configurations checked: 140  mismatches: 0
n=3 w=2 r=2: overlap=True  P(stale)=0.000  tolerates 1 down for writes, 1 for reads
n=3 w=1 r=1: overlap=False P(stale)=0.667  tolerates 2 down for writes, 2 for reads
n=3 w=3 r=1: overlap=True  P(stale)=0.000  tolerates 0 down for writes, 2 for reads
n=5 w=3 r=3: overlap=True  P(stale)=0.000  tolerates 2 down for writes, 2 for reads
n=5 w=2 r=2: overlap=False P(stale)=0.300  tolerates 3 down for writes, 3 for reads
```

The exhaustive check agrees with the proof on all 140 configurations. w = n, r = 1 gives fast reads but any single node outage blocks writes.

Now confirm the stale-read formula by simulation: a value v1 is on all replicas, then v2 reaches a random w of them, and a read asks a random r.

```python
rng = np.random.default_rng(0)
for n, w, r in [(3, 1, 1), (5, 2, 2), (5, 1, 3)]:
    stale = 0
    for _ in range(20_000):
        store = LeaderlessStore(n, w, r)
        store.write("x", "v1", reached=list(range(n)))
        store.write("x", "v2", reached=rng.choice(n, w, replace=False).tolist())
        stale += store.read("x", asked=rng.choice(n, r, replace=False).tolist(), repair=False) == "v1"
    print(f"n={n} w={w} r={r}: simulated {stale / 20_000:.3f}, formula {stale_read_probability(n, w, r):.3f}")
```

Expected output:

```text
n=3 w=1 r=1: simulated 0.670, formula 0.667
n=5 w=2 r=2: simulated 0.294, formula 0.300
n=5 w=1 r=3: simulated 0.396, formula 0.400
```

### Step 4: read repair and anti-entropy

A write reaches only 2 of 3 replicas. Reads with r = 2 always return the new value (2 + 2 > 3) and repair the stale copy when they happen to contact it. A key nobody reads stays stale until anti-entropy runs.

```python
store = LeaderlessStore(n=3, w=2, r=2)
store.write("hot", "v1", reached=[0, 1, 2])
store.write("cold", "v1", reached=[0, 1, 2])
store.write("hot", "v2", reached=[0, 1])
store.write("cold", "v2", reached=[0, 1])
print("stale copies before reads:", store.stale_copies("hot"), store.stale_copies("cold"))
print("read [0, 2] returns", store.read("hot", asked=[0, 2]))
print("stale copies after one read of hot:", store.stale_copies("hot"), store.stale_copies("cold"))
print("anti-entropy fixed", store.anti_entropy(), "copies; cold stale now:", store.stale_copies("cold"))
```

Expected output:

```text
stale copies before reads: 1 1
read [0, 2] returns v2
stale copies after one read of hot: 0 1
anti-entropy fixed 1 copies; cold stale now: 0
```

### Step 5: concurrent writes, siblings and version vectors

DDIA's shopping-cart example: two clients edit the same cart on one replica without seeing each other's latest write. Each client sends back the version it last read and the merge of the values it saw.

```python
cart = VersionedKeyStore()
c1, v1 = cart.write("cart", ["milk"], 0)                         # client 1
c2, v2 = cart.write("cart", ["eggs"], 0)                         # client 2, has not seen milk
c1, v1 = cart.write("cart", ["milk", "flour"], v1)               # client 1, saw version 1
c2, v2 = cart.write("cart", sorted({x for s in c2 for x in s} | {"ham"}), v2)
c1, v1 = cart.write("cart", sorted({x for s in c1 for x in s} | {"bacon"}), v1)
print("siblings:", c1, " version:", v1)
print("merged by union:", sorted(set().union(*c1)))
```

Expected output:

```text
siblings: [['eggs', 'ham', 'milk'], ['bacon', 'eggs', 'flour', 'milk']]  version: 5
merged by union: ['bacon', 'eggs', 'flour', 'ham', 'milk']
```

No write was lost: the two remaining siblings are concurrent, and the application merges them (a union here; removals would need tombstones, markers that an item was deleted). Compare last write wins, which keeps only the newest timestamp. Suppose client 2 really did write later, after reading client 1's cart, but its clock runs 50 ms behind:

```python
writes = [(1000.000, ["milk", "flour"]),            # client 1 at its clock time
          (1000.020 - 0.050, ["milk", "flour", "ham"])]  # client 2, 20 ms later, clock 50 ms slow
print("LWW keeps:", lww(writes))
```

Expected output:

```text
LWW keeps: ['milk', 'flour']
```

The causally later write is silently discarded. Version vectors avoid trusting clocks. Two replicas A and B:

```python
x = {"A": 2, "B": 1}
y = {"A": 2, "B": 2}
z = {"A": 3, "B": 1}
print("x vs y:", vv_compare(x, y), "| y vs z:", vv_compare(y, z), "| x vs z:", vv_compare(x, z))
m = vv_merge(y, z)
print("merge(y, z) =", dict(sorted(m.items())), "->", vv_compare(y, m), "and", vv_compare(z, m))
```

Expected output:

```text
x vs y: before | y vs z: concurrent | x vs z: before
merge(y, z) = {'A': 3, 'B': 2} -> before and before
```

y and z each saw a write the other did not, so both are kept until a write that has seen both supersedes them: a new write whose vector dominates both, for example {A: 4, B: 2} if replica A accepts it (the merge {A: 3, B: 2} alone is not a write; the new write also increments its own replica's entry).

### Step 6: multi-leader write conflicts

Two datacenters each have a leader, and a user's shopping cart is edited in both within a fraction of a second. Each leader accepts its write at once (that is the point of multi-leader), and they exchange writes afterwards. Until then the two leaders disagree; after the exchange they must converge to one value, and the conflict policy decides which.

```python
reg = MultiLeaderRegister(2)
reg.write(0, 10.0, ["milk"])            # leader in datacenter A
reg.write(1, 10.2, ["eggs"])            # leader in datacenter B, neither has seen the other
print("before sync:", reg.value_lww(0), reg.value_lww(1))
reg.sync()
print("after sync, LWW:  ", reg.value_lww(0), reg.value_lww(1))
print("after sync, union:", reg.value_union(0), reg.value_union(1))
```

Expected output:

```text
before sync: ['milk'] ['eggs']
after sync, LWW:   ['eggs'] ['eggs']
after sync, union: ['eggs', 'milk'] ['eggs', 'milk']
```

Last write wins converged, but only by throwing the milk away: the two writes were concurrent (neither leader had seen the other), and the policy kept the one with the later timestamp. Keeping both and merging them by union loses nothing, at the price of an application-defined merge, and removals need tombstones. Every conflict policy must give the same answer on every leader, whatever order the writes arrive in; that is what "converge" means.

### Step 7: consistent prefix reads

A question is written, and 0.1 s later the answer to it. In a partitioned store the two may live on different partitions, each replicated with its own lag. A reader looks at a random moment up to 3 s after the question was written and sees each write once its replica has applied it.

```python
rng = np.random.default_rng(0)
for name, lag_q, lag_a in [("two partitions, question replica slow", 2.0, 0.05),
                           ("two partitions, answer replica slow", 0.05, 2.0),
                           ("one partition (one replication order)", 1.0, 1.0)]:
    print(f"{name:<38} answer seen without question: {prefix_violations(lag_q, lag_a, 20_000, rng):.1%}")
```

Expected output:

```text
two partitions, question replica slow  answer seen without question: 61.4%
two partitions, answer replica slow    answer seen without question: 0.0%
one partition (one replication order)  answer seen without question: 0.0%
```

When the question's replica is slower than the answer's, the reader sees the answer first in about 61% of the snapshots (the window from 0.15 s to 2 s out of 3 s, 1.85 / 3 = 0.617). When the lag is the other way round, or both writes go through one replication order, a reader can never see an answer without its question. That is why DDIA's fix is to send causally related writes to the same partition.

### Step 8: CRDTs, data types that merge themselves

`crdt_sim.py` has a `GCounter`, a `PNCounter` and an `ORSet`, each with a `merge` that returns the join of two states, and for contrast a last-write-wins set (`LWWSet`). First, three replicas count likes while partitioned, and then merge in two different orders.

```python
from crdt_sim import KINDS, GCounter, LWWRegister, LWWSet, ORSet, PNCounter, check_laws, random_run

a, b, c = PNCounter(), PNCounter(), PNCounter()
a.add("A", 5); b.add("B", 3); b.add("B", -1); c.add("C", 4); a.add("A", -2)     # three partitioned replicas
left = a.merge(b).merge(c)
right = c.merge(b.merge(a))
print("values:", a.value, b.value, c.value, "| merged either way:", left.value, right.value, "| equal states:", left == right)
print("merging the same message twice changes nothing:", left.merge(b).value, left.merge(left).value)
naive_total = a.value + b.value + c.value
print("naive 'add the totals' merge, applied twice:", naive_total, "->", naive_total + b.value, "(double counts)")
```

Expected output:

```text
values: 3 2 4 | merged either way: 9 9 | equal states: True
merging the same message twice changes nothing: 9 9
naive 'add the totals' merge, applied twice: 9 -> 11 (double counts)
```

Because each replica only raises its own slots and merge takes the maximum, receiving a state twice is harmless; adding totals together is not idempotent, so a repeated message double counts.

Now an observed-remove set against a last-write-wins set, on one scenario: both replicas have seen `x` added. Replica A then removes it, and at the same time replica B, which has not seen the removal, adds `x` again (say, a user re-subscribes while an admin unsubscribes the old entry).

```python
# OR-Set: add on A, copy to B, then A removes while B concurrently adds again
orset_a = ORSet(); orset_a.add("A", "x")
orset_b = ORSet().merge(orset_a)
orset_a.remove("x")
orset_b.add("B", "x")
print("OR-Set after merge:", orset_a.merge(orset_b).elements, "| the other order:", orset_b.merge(orset_a).elements)

# LWW set with the same story; the remover's clock is a bit ahead
lww_a = LWWSet(); lww_a.add("x", 1.0)
lww_b = LWWSet().merge(lww_a)
lww_a.remove("x", 4.0)
lww_b.add("x", 3.0)
print("LWW set after merge:", lww_a.merge(lww_b).elements, "(the concurrent add was dropped)")

reg_a, reg_b = LWWRegister(), LWWRegister()
reg_a.set("blue", 10.0, "A")
reg_b.set("green", 10.0, "B")                      # concurrent, identical timestamps: the replica id breaks the tie
print("LWW register after merge:", reg_a.merge(reg_b).value, "| other order:", reg_b.merge(reg_a).value)
```

Expected output:

```text
OR-Set after merge: {'x'} | the other order: {'x'}
LWW set after merge: set() (the concurrent add was dropped)
LWW register after merge: green | other order: green
```

The OR-Set keeps `x` because the remove only deleted the tag it had seen, and B's new add carries a new tag. The LWW set removed it because the remove's timestamp was larger, although the two operations were concurrent and the remover never saw the new add. The register shows the same trade for a single value: deterministic, converged, and the losing write is gone.

Finally, property tests over random operation sequences. Each trial runs three replicas that apply 60 random updates and gossip randomly; we check the three laws on their states and then merge all three in several random orders.

```python
print(f"{'type':<10} {'commutative':>12} {'associative':>12} {'idempotent':>11} {'all orders converge':>20}   (out of 300 trials)")
for kind in KINDS:
    r = check_laws(kind, 300)
    print(f"{kind:<10} {r['commutative']:>12} {r['associative']:>12} {r['idempotent']:>11} {r['converges']:>20}")
states = random_run("gcounter", 0)
print("a G-Counter replica after random gossip:", states["A"].slots, "= total increments seen", states["A"].value)
```

Expected output:

```text
type        commutative  associative  idempotent  all orders converge   (out of 300 trials)
gcounter            300          300         300                  300
pncounter           300          300         300                  300
orset               300          300         300                  300
lwwset              300          300         300                  300
a G-Counter replica after random gossip: {'A': 44, 'B': 17, 'C': 31} = total increments seen 92
```

All four types pass every trial, as the join laws guarantee. The LWW set is a CRDT too (it converges), so "converges" is not the same as "keeps what you meant": convergence is a minimum, and the OR-Set shows that the choice of merge rule decides what is lost.

## Use it

Real databases ship one of the log formats from the table. SQLite has no replication, but Python's `sqlite3` lets us show why statement-based replication breaks and logical logs do not, and how a new follower is set up from a snapshot plus catch-up. The example is an A/B-test assignment table whose arms are drawn at random. The logging code uses `RETURNING`, which needs SQLite 3.35 (2021) or newer; `sqlite3.sqlite_version` tells you which one your Python is linked to.

```python
import sqlite3

leader = sqlite3.connect(":memory:")
leader.execute("CREATE TABLE assign (user_id INTEGER PRIMARY KEY, arm INTEGER)")
statement_log, row_log = [], []          # two replication logs of the same writes


def leader_write(sql, params=()):
    """Run a write on the leader; log the statement and the rows it produced."""
    rows = leader.execute(sql + " RETURNING user_id, arm", params).fetchall()
    leader.commit()                      # a snapshot can only be taken between transactions
    statement_log.append((sql, params))
    row_log.extend(rows)                 # logical log: new value of each changed row


for u in range(1000):
    leader_write("INSERT INTO assign VALUES (?, 0)", (u,))
leader_write("UPDATE assign SET arm = abs(random()) % 2")    # randomise the arms

def table(conn):
    return conn.execute("SELECT user_id, arm FROM assign ORDER BY user_id").fetchall()

by_statement = sqlite3.connect(":memory:")
by_statement.execute("CREATE TABLE assign (user_id INTEGER PRIMARY KEY, arm INTEGER)")
for sql, params in statement_log:
    by_statement.execute(sql, params)

by_row = sqlite3.connect(":memory:")
by_row.execute("CREATE TABLE assign (user_id INTEGER PRIMARY KEY, arm INTEGER)")
by_row.executemany("INSERT OR REPLACE INTO assign VALUES (?, ?)", row_log)

print("statement-based follower matches leader:", table(by_statement) == table(leader))
print("row-based follower matches leader:      ", table(by_row) == table(leader))
```

Expected output:

```text
statement-based follower matches leader: False
row-based follower matches leader:       True
```

Replaying `random()` on the follower drew new arms, so users would be in one arm on the leader and possibly another on the replica: an A/B test whose assignment depends on which replica answered. The logical log ships the result, not the recipe.

Now add a follower while writes continue: snapshot, remember the log position, keep writing, then catch up from that position.

```python
snapshot_position = len(row_log)
follower = sqlite3.connect(":memory:")
leader.backup(follower)                               # consistent snapshot
for u in range(1000, 1100):                           # writes keep arriving
    leader_write("INSERT INTO assign VALUES (?, ?)", (u, u % 2))
follower.executemany("INSERT OR REPLACE INTO assign VALUES (?, ?)", row_log[snapshot_position:])
print("rows:", len(table(follower)), " follower caught up:", table(follower) == table(leader))
```

Expected output:

```text
rows: 1100  follower caught up: True
```

In production the same knobs have names. PostgreSQL streams its write-ahead log to standbys and makes some of them synchronous with `synchronous_standby_names`; its logical replication ships row changes. Cassandra lets each query choose its consistency level (`ONE`, `QUORUM`, `ALL`), which is choosing w and r per request ([PostgreSQL documentation](#references), [Cassandra documentation](#references)).

## Common mistakes

- **Testing against one database.** Replication lag never appears on a laptop. Inject lag in tests (as Step 1 does) for any code that writes and then reads.
- **Assuming w + r > n means "always fresh".** Sloppy quorums, LWW with skewed clocks, partial write failures and restores from stale backups all break it.
- **Using last write wins for data you cannot lose.** LWW drops concurrent writes and, with clock skew, causally later ones. Use it only for data written once or where losing updates is acceptable (a cache).
- **Statement-based replication with nondeterminism.** `random()`, `NOW()` and auto-increment differ between replicas; ship row values.
- **Promoting the wrong follower.** After a failover, the lost writes are about write rate × lag of the promoted follower; anything outside the database that referenced them (caches, IDs in other systems, logged training data) is now inconsistent.

## Summary

- Replicate for availability, latency and read throughput; the hard part is changes.
- Single-leader: one writer, a replication log, synchronous (safe, stalls) or asynchronous (fast, may lose confirmed writes on failover); semi-synchronous keeps one follower in sync.
- Replication lag causes stale reads. Read-your-writes, monotonic reads and consistent prefix reads are separate guarantees with separate fixes (leader or offset-aware reads, sticky replicas, causal ordering).
- Multi-leader and leaderless designs accept writes in several places and must handle conflicts: avoid them, merge them, or (losing data) apply last write wins.
- Quorums: w + r > n guarantees overlap; with random sets, P(stale) = C(n−w, r)/C(n, r). Read repair and anti-entropy fix stale replicas.
- Conflict handling ladder: avoid (route to one leader), converge deterministically (LWW, replica precedence, merge), or resolve with code on write or on read. A conflict can be an invariant (a double booking), not only two writes to one key. CRDTs (G-Counter, PN-Counter, OR-Set) merge by construction because their merge is commutative, associative and idempotent; the OR-Set keeps a concurrent add that an LWW set loses.
- Design for the worst lag, not the average; keep cross-device "last write" metadata in one place; monitor lag as log position difference (impossible in leaderless systems).
- Concurrent means "neither knew about the other". Version numbers (one replica) and version vectors (many) detect it so that siblings are kept and merged, not dropped.

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapter 5, "Replication".
- Terry, D. B., Demers, A. J., Petersen, K., Spreitzer, M. J., Theimer, M. M., Welch, B. B. (1994). Session guarantees for weakly consistent replicated data. *3rd International Conference on Parallel and Distributed Information Systems (PDIS)*. https://doi.org/10.1109/PDIS.1994.331722
- Parker, D. S., Popek, G. J., Rudisin, G., et al. (1983). Detection of mutual inconsistency in distributed systems. *IEEE Transactions on Software Engineering*, 9(3), 240–247. https://doi.org/10.1109/TSE.1983.236733
- Lamport, L. (1978). Time, clocks, and the ordering of events in a distributed system. *Communications of the ACM*, 21(7), 558–565. https://doi.org/10.1145/359545.359563
- Shapiro, M., Preguiça, N., Baquero, C. and Zawirski, M. (2011). Conflict-free replicated data types. *Stabilization, Safety, and Security of Distributed Systems (SSS)*, Lecture Notes in Computer Science 6976, 386-400.
- Bailis, P., Venkataraman, S., Franklin, M. J., Hellerstein, J. M. and Stoica, I. (2012). Probabilistically bounded staleness for practical partial quorums. *Proceedings of the VLDB Endowment* 5(8), 776-787.
- DeCandia, G., Hastorun, D., Jampani, M., et al. (2007). Dynamo: Amazon's highly available key-value store. *21st ACM Symposium on Operating Systems Principles (SOSP)*. https://doi.org/10.1145/1294261.1294281
- Newland, J. (2012). GitHub availability this week. GitHub blog, September 14, 2012.
- PostgreSQL documentation. High availability, load balancing, and replication. https://www.postgresql.org/docs/current/high-availability.html
- Apache Cassandra documentation. How are read and write consistency levels handled? https://cassandra.apache.org/doc/latest/
