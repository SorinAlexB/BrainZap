# 15.6 Partitioning and sharding

> Track: **Core** · Time: ~80 min · Prerequisites: [15.1 Reliable, scalable, maintainable systems](../01-reliability-scalability-maintainability/README.md), [15.5 Replication](../05-replication/README.md), [3.1 Probability basics](../../03-probability-and-statistics/01-probability-basics/README.md)
>
> You will be able to: choose between key-range and hash partitioning for a workload, measure skew and relieve a hot key, explain why `hash(key) mod N` is a bad way to rebalance and how consistent hashing with virtual nodes and fixed partition counts fix it, compare local and global secondary indexes by how many partitions a read and a write touch, and merge per-shard answers into an exact global top-k.

This chapter accompanies chapter 6 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "Partitioning". It is a Core chapter and needs none of the Deep chapters 15.2 to 15.4. Text is paraphrased; the simulations are our own.

**Origin.** Splitting a database across machines by key is the "shared-nothing" design that Michael Stonebraker argued for in 1986 ([Stonebraker 1986](#references)). Consistent hashing was introduced by Karger and colleagues in 1997 for spreading web caches over changing sets of servers ([Karger et al. 1997](#references)), and was adopted for databases by Amazon's Dynamo ([DeCandia et al. 2007](#references)).

## Why this matters

Your feature store holds one row per user, 400 GB in total, and one machine cannot serve the read load. You split it over 10 machines by `user_id mod 10`. It works until traffic grows and you add an eleventh: now `user_id mod 11` sends about 91% of all users to a different machine, so the new machine starts empty, every cache is cold, and ten machines spend a night copying data while serving production. Or you key a click-event table by timestamp, and every write of the current minute lands on the same machine while the other nine sit idle. Partitioning looks like a bookkeeping detail and is in fact where most large systems are won or lost.

## Intuition

**Replication** (15.5) keeps a full copy of the data on several machines. **Partitioning** (called sharding in MongoDB, Elasticsearch and others, a region in HBase, a tablet in Bigtable, a vnode in Cassandra, a vBucket in Couchbase) splits the data so that each record belongs to exactly one partition and each partition can live on a different machine. The two combine: each partition is itself replicated, so a node stores several partitions, some as leader and some as follower.

```mermaid
flowchart LR
  C[Client] --> R[Router]
  R --> N1[Node 1: P0 leader, P3 follower]
  R --> N2[Node 2: P1 leader, P0 follower]
  R --> N3[Node 3: P2 leader, P1 follower]
```

The goal is to spread **data** and **query load** evenly, so that ten machines handle ten times what one does. Spread unevenly, the partitioning is **skewed**, and a partition with a disproportionate load is a **hot spot**. With a hot spot, adding machines helps nothing: the busiest one sets the speed of the whole system. This is the tail-latency argument of [15.1](../01-reliability-scalability-maintainability/README.md) again: an operation that has to wait for the slowest partition is only as fast as that one.

Two questions organise the chapter.

1. **Which partition does a key belong to?** Key ranges or a hash (next section), and how to cope with skew.
2. **How do we change our mind?** When nodes are added or fail, partitions must move. Secondary indexes and request routing are the other complications.

## The idea, precisely

### Partitioning by key range

Assign each partition a continuous range of keys, like the volumes of a printed encyclopedia. If you know the boundaries you know which partition holds a key, and a **range scan** ("all readings from 10:00 to 11:59") touches only the partitions that overlap the range. Keys stay sorted inside each partition, so a scan reads them in order. Bigtable, HBase and RethinkDB work this way.

The boundaries should follow the data, not the key space: if most names start with S, a partition per letter is lopsided. Boundaries are chosen by hand or automatically (below).

The drawback is that some access patterns create hot spots. If the key is a timestamp, all writes for "now" go to the one partition whose range contains the current time, while the others idle. The usual fix is to put something else first in the key, such as a sensor id, so that simultaneous writes from many sensors spread out; a scan over a time range for one sensor is still a range scan, but a scan across all sensors now needs one query per sensor.

### Partitioning by hash of key

Apply a hash function to the key and assign partitions by hash value. A good hash turns even very similar keys into uniformly random values, so keys spread evenly. Two common ways: `hash(key) mod n`, or cut the hash space (say 0 to 2³² − 1) into n equal contiguous ranges and send each key to the range its hash falls in (Cassandra and MongoDB do the second). Use a hash that gives the same answer in every process: Python's built-in `hash()` for strings is salted per run and would send the same key to different places after a restart. Our code uses BLAKE2b.

The price is the sorted order: neighbouring keys are scattered, and a range scan has to query every partition. Cassandra offers a compromise, the **compound key**: only the first column is hashed to pick the partition, and the remaining columns keep rows sorted inside it. Key (`user_id`, `timestamp`) gives even spread across users and cheap "this user's events between two times" scans, since one user's rows sit together, sorted by time.

### Skew and hot spots

Hashing balances *keys*, not *requests*. If one key receives a large share of the traffic (a celebrity's profile, a viral item, a default value such as `user_id = 0` used by every anonymous request), the partition holding it is hot however well the other keys are spread, and hashing cannot split a single key.

How bad can it get? Suppose requests follow a **Zipf distribution**: the key of rank r (r = 1 for the most popular) is requested with probability proportional to 1/r. For n keys the normalising constant is the harmonic number Hₙ = 1 + 1/2 + … + 1/n, so the top key's share is 1/Hₙ. For n = 10,000, H₁₀,₀₀₀ ≈ 9.79, so one key out of ten thousand receives about 10.2% of all requests. With 16 partitions a fair share is 6.25%, so the partition holding that key already carries more than its fair share from that one key, before counting the other keys it hosts.

An application-level fix is **hot-key splitting**: for the few keys known to be hot, append a random suffix to each write (`k#0` to `k#7`), which spreads the writes across up to 8 partitions. The cost moves to reads: reading the key now means querying all 8 sub-keys and combining them, so you track which keys are split. Most data systems do not do this for you; it is a decision for the application.

### Rebalancing: moving partitions without moving everything

Over time the query load grows, the dataset grows, or a machine fails. All of these call for moving data between nodes. A good rebalancing scheme keeps load fairly shared afterwards, keeps the database serving during the move, and moves **no more data than needed**.

**Why not `hash(key) mod N`?** The number of nodes changes, so every key's partition changes. Let keys be spread uniformly, and go from a nodes to b nodes. A key k stays put exactly when k mod a = k mod b (taking k as the hash value). Take b = a + 1. The pair (k mod a, k mod (a + 1)) repeats with period a(a + 1), and for k in the first period the two remainders agree only when k < a, which is a of the a(a + 1) values. So a fraction a / (a(a + 1)) = 1/(a + 1) of the keys stay and a/(a + 1) move. Going from 10 to 11 nodes moves 10/11 = 91% of the data, when the ideal is the 1/11 = 9% the new node should hold.

#### Fixed number of partitions

Create many more partitions than nodes (say 1,000 partitions for 10 nodes) and assign several to each node. A key's partition, `hash(key) mod 1000`, never changes; only the partition-to-node table does. When a node joins, it steals whole partitions from the others until it has about its fair share; when a node leaves, its partitions are spread among the rest. Only whole partitions travel, and the old assignment keeps serving reads during the transfer. Elasticsearch, Couchbase and Riak use this style. The number of partitions is fixed at set-up, so it must be large enough for future growth (each partition has management overhead) and small enough that one partition is not unwieldy: if the data grows far past what you expected, partitions become huge and expensive to move and recover.

#### Dynamic partitioning

For key-range partitioning a fixed set of boundaries chosen at the start is useless if the data ends up elsewhere, and reconfiguring by hand is a chore. So range-partitioned systems (HBase, RethinkDB, MongoDB with range sharding) **split** a partition when it grows past a configured size, into two roughly equal halves, and **merge** neighbours when they shrink, much as a B-tree splits a page. A new database with one partition has one partition's worth of capacity until it splits, so some systems allow pre-splitting. Dynamic partitioning also works for hash-partitioned data.

#### Proportional to nodes

Cassandra and Ketama keep a fixed number of partitions *per node*; the partition size grows with the dataset while the node count is fixed, and a new node splits randomly chosen existing partitions and takes over half of each. This is the same idea as virtual nodes in a consistent-hashing ring, below.

#### Consistent hashing and virtual nodes

Consistent hashing ([Karger et al. 1997](#references)) puts both nodes and keys on a ring, the hash space 0 to 2⁶⁴ − 1 wrapped round. A key belongs to the first node point clockwise from the key's hash. Adding a node adds a point and takes over only the arc between it and its predecessor; every other key stays. If the new node, one of N + 1, ends up with an expected share 1/(N + 1) of the ring, then **on average 1/(N + 1) of the keys move**, against N/(N + 1) for mod-N.

One point per node is lumpy: arcs between random points on a ring are very uneven, and the load follows the arcs. The fix is **virtual nodes**: each machine puts v points on the ring, and owns the union of their arcs. A node's share is the sum of v random arcs, and relative variation shrinks as 1/√v (a sum of v independent arcs of mean m and standard deviation about m has relative standard deviation 1/√v). Virtual nodes also let a stronger machine take more points, and a failed machine's load is shared among many others instead of falling on one neighbour. Dynamo-style stores replicate a key to the next n *distinct* machines clockwise, the **preference list**.

A word of caution from DDIA: "consistent hashing" is used loosely. Many systems that advertise it use something different, and for databases the original ring works less well than fixed or dynamic partitions with an explicit assignment table. Treat it as one technique among those above rather than the answer. Another way to get minimal movement is **rendezvous hashing** ([Thaler and Ravishankar 1998](#references)), which you will implement in the exercises.

#### Automatic or manual rebalancing

Rebalancing is expensive: it reroutes requests, moves a lot of data over the network and loads machines that are already busy. A system that rebalances automatically when it thinks a node is dead can turn a slow node into a cascade: the overloaded node is declared dead, its data moves onto the others, they slow down, and so on. Because of this, many systems keep a human in the loop, so that the rebalance is proposed by the system and approved by an operator.

### Secondary indexes

Everything so far assumed lookup by one primary key. Real applications also search by other attributes ("all red cars", "all users in Lisbon"), which are **secondary indexes**. They do not identify a record uniquely and they do not map neatly onto partitions. There are two designs.

**Local (document-partitioned) index.** Each partition keeps an index of only its own documents. A write touches one partition, and the index update is local. But the red cars are spread over all partitions, so a read by attribute must be sent to every partition and the results combined: **scatter-gather**. Even when partitions run in parallel, the read is as slow as the slowest of them (15.1's tail amplification) and its cost grows with the partition count. MongoDB, Cassandra, Elasticsearch and others use local indexes.

**Global (term-partitioned) index.** One index covers all the data, and it is itself partitioned, by the term, say with `color=red` on index partition 3. A read by attribute asks one index partition. The price is on writes: one document write updates the document's partition and one index partition per indexed attribute, usually different machines, so keeping it in sync would need a distributed transaction across partitions, which many databases lack and which is slow where available; global indexes are therefore usually updated asynchronously and can lag behind. Choose by workload: many attribute reads and few writes favour global; many writes favour local.

```mermaid
flowchart TB
  subgraph Local
    Q1[Query color=red] --> P0[P0 index]
    Q1 --> P1[P1 index]
    Q1 --> P2[P2 index]
  end
  subgraph Global
    Q2[Query color=red] --> I3[Index partition for color=red]
    I3 -.-> D0[docs on P0]
    I3 -.-> D2[docs on P2]
  end
```

### Request routing

A client that wants key k must find the node that holds its partition, and the answer changes whenever partitions move. Three arrangements: the client contacts any node, which forwards the request if needed; a routing tier knows the map and forwards (a partition-aware load balancer); or clients know the map themselves. In all three something must agree on the current map. Many systems rely on a separate coordination service such as ZooKeeper to keep it, and nodes and routers subscribe to changes; others (Cassandra, Riak) spread changes by a **gossip protocol** between nodes, so any node can serve as the router.

### ML systems that partition

- **Feature stores and embedding tables** are keyed by entity id and hash-partitioned; a hot item or the anonymous user is exactly the skew problem above.
- **Streaming systems** such as Kafka keep a topic as partitions and choose a partition from the message key, so all events of one user arrive in order at one consumer. A hot user is a hot partition. Consumers and partitions are rebalanced when workers join or leave.
- **Vector and search indexes** are sharded; a nearest-neighbour query is scatter-gather over the shards, and each shard returns its own best k. The coordinator merges (Step 7).
- **Training data** is sharded across workers by file or by hash of an id; a split decided by a hash of an id stays stable when new rows arrive, which a shuffled-index split does not (Step 7). Sharding the model itself (tensor, pipeline and data parallelism) is in [14.5](../../14-ml-production/05-distributed-training/README.md).

## Build it

The code lives in [`src/partitioning_sim.py`](src/partitioning_sim.py).

### Step 1: range, hash and compound keys on time-ordered writes

Keys are minutes since midnight. Eight range partitions of three hours each; 6,000 writes that all happen in hour 10 (minutes 600 to 659):

```python
import numpy as np

from partitioning_sim import (DocumentPartitionedIndex, FixedPartitionCluster, HashRing,
                              RangePartitioner, TermPartitionedIndex, compound_partition,
                              hash_partition, hash_split, imbalance, load_counts, moved_fraction,
                              quantile_boundaries, salted_requests, sample_zipf_requests,
                              scatter_gather_top_k, zipf_probabilities)

n = 8
by_time = RangePartitioner([3 * 60 * h for h in range(1, 8)])
writes = list(range(600, 660)) * 100
print("range by time:", load_counts([by_time.partition_of(t) for t in writes], n))
print("hash of time :", load_counts([hash_partition(t, n) for t in writes], n))
print("scan 10:00-11:59 touches, range:", list(by_time.partitions_for_range(600, 719)),
      "hash:", sorted({hash_partition(t, n) for t in range(600, 720)}))
sensors = [f"sensor{i}" for i in range(200)]
cw = [(s, t) for s in sensors for t in range(600, 630)]
print("compound (sensor, time):", load_counts([compound_partition(k, n) for k in cw], n))
print("one sensor's scan touches:", {compound_partition((sensors[7], t), n) for t in range(600, 720)})
```

```text
range by time: [0, 0, 0, 6000, 0, 0, 0, 0]
hash of time : [800, 400, 700, 600, 700, 1300, 1100, 400]
scan 10:00-11:59 touches, range: [3] hash: [0, 1, 2, 3, 4, 5, 6, 7]
compound (sensor, time): [840, 630, 720, 930, 780, 510, 630, 960]
one sensor's scan touches: {0}
```

Range partitioning put every write on partition 3 (the hour-10 range); hashing spread them, with uneven counts only because there are 60 distinct keys. The scan shows the other side: the range scan touches one partition, the hash scan all eight. The compound key spreads writes (200 sensors by 30 minutes, instead of 60 distinct times) and keeps one sensor's scan on a single partition.

### Step 2: boundaries must follow the data

Keys are 20,000 log-normal numbers, which are heavily skewed. Even-width boundaries between the smallest and the largest key leave one partition with almost everything; equal-depth boundaries (quantiles of a sample) give each partition the same count.

```python
rng = np.random.default_rng(1)
ids = np.sort(rng.lognormal(0, 1.5, 20000))
even = RangePartitioner(list(np.linspace(ids.min(), ids.max(), 9)[1:-1]))
quant = RangePartitioner(quantile_boundaries(ids, 8))
print("even-width :", load_counts([even.partition_of(k) for k in ids], 8))
print("equal-depth:", load_counts([quant.partition_of(k) for k in ids], 8))
```

```text
even-width : [19895, 71, 20, 7, 3, 1, 1, 2]
equal-depth: [2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500]
```

### Step 3: a hot key defeats hashing; splitting it helps

200,000 requests over 10,000 keys with Zipf exponent 1, hash-partitioned into 16 partitions. `imbalance` is the busiest partition's load over the mean.

```python
reqs = sample_zipf_requests(200_000, 10_000, 1.0, seed=0)
print("top key share: formula", round(zipf_probabilities(10_000, 1.0)[0], 4),
      "simulated", round(float(np.mean(reqs == 0)), 4))
c = load_counts([hash_partition(f"k{k}", 16) for k in reqs], 16)
print(c, "imbalance", round(imbalance(c), 2))
salted = salted_requests(reqs, hot_key=0, n_salts=8, seed=1)
c2 = load_counts([hash_partition(k, 16) for k in salted], 16)
print(c2, "imbalance", round(imbalance(c2), 2))
```

```text
top key share: formula 0.1022 simulated 0.103
[20452, 11915, 8915, 15447, 8182, 6861, 7393, 27432, 8238, 11019, 8328, 6923, 11403, 19173, 14923, 13396] imbalance 2.19
[20452, 14459, 8915, 18048, 8182, 6861, 7393, 9398, 10746, 16163, 10924, 6923, 11403, 19173, 14923, 16037] imbalance 1.64
```

The formula 1/H₁₀,₀₀₀ ≈ 0.1022 matches the simulation. Splitting the hottest key into 8 sub-keys lowers the imbalance from 2.19 to 1.64, not to 1: the second-most popular key (half as popular as the first) is hot too, and so on down the Zipf tail. Hot-key splitting is applied to the few keys whose share is large, and it makes every read of those keys 8 times more expensive.

### Step 4: how much data moves when a node is added?

100,000 keys on 10 nodes, then an eleventh node joins. Three schemes: `hash mod N`, a consistent-hashing ring with 100 virtual nodes per machine, and 1,000 fixed partitions.

```python
keys = [f"user{i}" for i in range(100_000)]
nodes10 = [f"n{i}" for i in range(10)]

mod_moved = moved_fraction(keys, lambda k: hash_partition(k, 10), lambda k: hash_partition(k, 11))
ring10, ring11 = HashRing(nodes10, vnodes=100), HashRing(nodes10 + ["n10"], vnodes=100)
ring_moved = moved_fraction(keys, ring10.node_for, ring11.node_for)

fixed = FixedPartitionCluster(1000, nodes10)
owner_before = dict(fixed.assignment)
moved_partitions = fixed.add_node("n10")
fixed_moved = np.mean([owner_before[fixed.partition_of(k)] != fixed.node_for(k) for k in keys])

print(f"mod N        : moved {mod_moved:.4f}   (theory 10/11 = {10 / 11:.4f})")
print(f"ring, v=100  : moved {ring_moved:.4f}   (theory 1/11  = {1 / 11:.4f})")
print(f"1000 fixed   : moved {fixed_moved:.4f} = {len(moved_partitions)} partitions of 1000")
print("partitions per node after:", sorted(fixed.partitions_per_node().values()))
```

```text
mod N        : moved 0.9103   (theory 10/11 = 0.9091)
ring, v=100  : moved 0.0879   (theory 1/11  = 0.0909)
1000 fixed   : moved 0.0886 = 90 partitions of 1000
partitions per node after: [90, 91, 91, 91, 91, 91, 91, 91, 91, 91, 91]
```

Mod-N moves 91% as derived. The ring moves 8.8%, close to the expected 1/11 = 9.1% (it varies with the points hashed). Fixed partitions move exactly 90 whole partitions, the new node's fair share of 1000 // 11, and every node ends with 90 or 91. Notice that with the ring or the fixed table, every key that moves goes *to the new node*; with mod-N, keys also shuffle between old nodes.

### Step 5: virtual nodes even out the ring

`HashRing.shares()` returns the exact fraction of the ring each node owns, so no key sampling is needed. For each number of virtual nodes v we average over 20 different rings of 10 machines and report the standard deviation of a node's share relative to a fair share of 1/10, and the largest relative share.

```python
print(" v   relative std   (exact)     largest share / fair share")
for v in [1, 10, 100, 1000]:
    stds, maxes = [], []
    for t in range(20):
        ring = HashRing([f"r{t}-n{i}" for i in range(10)], vnodes=v)
        s = np.array(list(ring.shares().values())) * 10
        stds.append(s.std())
        maxes.append(s.max())
    print(f"{v:>4}   {np.mean(stds):10.3f}   {3 / np.sqrt(10 * v + 1):10.3f}   {np.mean(maxes):10.2f}")
ring = HashRing(nodes10, vnodes=100)
print(ring.preference_list("user42", 3), "primary:", ring.node_for("user42"))
```

```text
 v   relative std   (exact)     largest share / fair share
   1        0.833        0.905         2.78
  10        0.284        0.299         1.53
 100        0.087        0.095         1.14
1000        0.030        0.030         1.05
['n0', 'n4', 'n6'] primary: n0
```

With one point per machine the busiest machine owns on average 2.8 times its fair share, which is why a bare ring is not used in practice. By 100 virtual nodes the spread is about 9% and by 1,000 about 3%, following roughly 1/√v. The exact value for 10 machines is 3/√(10v + 1): a machine's share is Beta(v, 9v) distributed, with relative standard deviation √(9/(10v + 1)). It sits a little below 1/√v in every row because the 10 shares must sum to one, and our 20-ring averages scatter around it. The preference list is the three distinct machines a Dynamo-style store would replicate `user42` to.

### Step 6: local versus global secondary indexes

5,000 documents, each with a `color` (6 values) and a `make` (20 values), in 8 partitions. Count the partitions that a write and a read touch.

```python
rng = np.random.default_rng(2)
colors = ["red", "blue", "green", "black", "white", "silver"]
docs = {i: {"color": colors[int(rng.integers(6))], "make": f"m{int(rng.integers(20))}"}
        for i in range(5000)}
local, global_ = DocumentPartitionedIndex(8), TermPartitionedIndex(8)
w_local = [local.put(i, a) for i, a in docs.items()]
w_global = [global_.put(i, a) for i, a in docs.items()]
hits_l, parts_l = local.query("color", "red")
hits_g, parts_g = global_.query("color", "red")
truth = {i for i, a in docs.items() if a["color"] == "red"}
print("red cars:", len(hits_l), "same answer:", hits_l == hits_g == truth)
print("read touches  : local", parts_l, "partitions, global", parts_g)
print("write touches : local", np.mean(w_local), "partitions, global", round(float(np.mean(w_global)), 3))
```

```text
red cars: 838 same answer: True
read touches  : local 8 partitions, global 1
write touches : local 1.0 partitions, global 2.828
```

Both designs return the same 838 documents. The local index reads from all 8 partitions and writes to 1; the global one reads from 1 and writes on average 2.8 (the document's partition plus an index partition for each of its 2 attributes, minus coincidences). By [15.1](../01-reliability-scalability-maintainability/README.md), if each partition is slow with probability 1%, a scatter-gather over 8 is slow with probability 1 − 0.99⁸ = 7.7%, and the gap grows with the partition count.

### Step 7: scatter-gather top-k and a hash-based split

A sharded nearest-neighbour or search index answers a top-k query by asking each shard for its own top k and merging. The merge is exact: an item in the global top k has fewer than k items above it anywhere, so it is in its own shard's top k.

```python
rng = np.random.default_rng(3)
scores = rng.random(1000)
shards = [[(float(scores[i]), i) for i in range(1000) if hash_partition(i, 4) == s] for s in range(4)]
merged = scatter_gather_top_k(shards, 5)
exact = sorted(((float(s), i) for i, s in enumerate(scores)), reverse=True)[:5]
print("merged top-5 equals exact top-5:", merged == exact, [i for _, i in merged])

before = {i: hash_split(i) for i in range(1000)}
after = {i: hash_split(i) for i in range(1500)}
print("old rows keep their split after 500 rows are added:", all(before[i] == after[i] for i in before))
print("test fraction:", round(sum(v == "test" for v in after.values()) / 1500, 3))
```

```text
merged top-5 equals exact top-5: True [156, 532, 890, 658, 898]
old rows keep their split after 500 rows are added: True
test fraction: 0.185
```

The same idea in ML: deciding "train or test" from a hash of the row id keeps every example on the same side forever, even as the dataset grows or is reshuffled, which prevents the leakage that comes from re-splitting a growing table at random.

## Use it

Production systems already implement all of this, and you rarely build it. The practical skill is to look at a system's partitioning settings and predict their consequences. For instance, a **Kafka** topic with 12 partitions and records keyed by user id guarantees order per user but caps a consumer group at 12 parallel consumers and sends a hot user's traffic to a single partition. A **Cassandra** table with primary key `((user_id), ts)` hashes `user_id` for the partition and sorts by `ts` inside it, which is the compound key of Step 1. Elasticsearch fixes a shard count at index creation and routes by a hash of the document id, a fixed-partition design. We cannot run these here, so the check below is against the standard library: a stable hash must agree with `hashlib` and our ring must agree with a brute-force "first point clockwise" search.

```python
import bisect
import hashlib

from partitioning_sim import stable_hash

assert stable_hash("user1") == int.from_bytes(hashlib.blake2b(b"user1", digest_size=8).digest(), "big")

ring = HashRing(nodes10, vnodes=20)
points = sorted((stable_hash(f"{n}#{i}"), n) for n in nodes10 for i in range(20))
def brute(key):
    h = stable_hash(key)
    j = bisect.bisect_right([p for p, _ in points], h) % len(points)
    return points[j][1]
print("ring agrees with brute force on 5,000 keys:", all(ring.node_for(k) == brute(k) for k in keys[:5000]))
```

```text
ring agrees with brute force on 5,000 keys: True
```

## Common mistakes

- **Using `hash(key) mod N` where N can change.** Adding one node to ten moves 91% of the data. Use many fixed partitions, a ring with virtual nodes, or dynamic splitting.
- **Python's built-in `hash()` for placement.** String hashes are randomised per process, so two machines (or one machine after a restart) disagree. Use a stable hash such as BLAKE2b, MD5 or MurmurHash.
- **Assuming a good hash prevents hot spots.** It spreads keys, not traffic; one popular key stays on one partition. Measure load per partition, not just keys per partition.
- **Monotonic keys under range partitioning.** Timestamps and auto-increment ids send all new writes to the last partition. Prefix with a high-cardinality value or hash.
- **Scatter-gather everywhere.** A local secondary index makes every attribute query touch every partition; with 100 partitions even rare slow partitions make the query slow. Check the query rate before choosing it.
- **Too few fixed partitions.** If you start with partitions equal to nodes you cannot add a node without splitting; if the count is far below what the data will need, partitions become too large to move.

## Summary

- Partitioning splits data so each record lives in one partition; combine with replication for fault tolerance. The aim is even data and even load; a skewed partitioning has hot spots, and the hottest partition sets system speed.
- Key-range partitioning keeps keys sorted and supports range scans, but timestamp-like keys create hot spots. Hash partitioning spreads keys and loses order; a compound key (hash the first part, sort by the rest) gets both for the right queries.
- A hash cannot split a single hot key. Application-level key splitting spreads its writes at the price of reads that fan out.
- `hash mod N` moves N/(N + 1) of the data when a node is added; a fixed partition count, a consistent-hashing ring with virtual nodes (about 1/(N + 1) moves; load spread shrinks as 1/√v) or dynamic splitting move far less.
- Secondary indexes: local indexes are cheap to write and need scatter-gather reads; global indexes read from one place and write to several.
- Requests must be routed to the right node: any-node forwarding, a routing tier, or partition-aware clients, with a coordination service or gossip to keep the map.
- In ML: feature stores, Kafka topics, sharded vector indexes (top-k merge) and hash-based train/test splits all use these ideas.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapter 6, "Partitioning".
- Karger, D., Lehman, E., Leighton, T., Panigrahy, R., Levine, M., Lewin, D. (1997). Consistent hashing and random trees: distributed caching protocols for relieving hot spots on the World Wide Web. *Proceedings of the 29th ACM Symposium on Theory of Computing (STOC)*, 654-663. https://doi.org/10.1145/258533.258660
- DeCandia, G., et al. (2007). Dynamo: Amazon's highly available key-value store. *Proceedings of the 21st ACM Symposium on Operating Systems Principles (SOSP)*, 205-220. https://doi.org/10.1145/1294261.1294281
- Stonebraker, M. (1986). The case for shared nothing. *IEEE Database Engineering Bulletin*, 9(1), 4-9.
- Thaler, D. G., Ravishankar, C. V. (1998). Using name-based mappings to increase hit rates. *IEEE/ACM Transactions on Networking*, 6(1), 1-14. https://doi.org/10.1109/90.663936
- Dean, J., Barroso, L. A. (2013). The tail at scale. *Communications of the ACM*, 56(2), 74-80. https://doi.org/10.1145/2408776.2408794
