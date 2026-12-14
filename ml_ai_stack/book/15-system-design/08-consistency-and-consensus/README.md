# 15.8 Consistency and consensus

> Track: **Deep** · Time: ~90 min · Prerequisites: [15.5 Replication](../05-replication/README.md), [15.7 Transactions and isolation](../07-transactions/README.md), [15.1 Reliable, scalable, maintainable systems](../01-reliability-scalability-maintainability/README.md)
>
> You will be able to: tell linearizability from serializability, check a small history for linearizability with a program, state the CAP theorem without the folklore, order events with Lamport and vector clocks, build total order broadcast from timestamps, show why two-phase commit blocks, and watch a simplified Raft cluster elect leaders and keep its safety properties under crashes and partitions.

This chapter accompanies chapter 9 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "Consistency and Consensus", and leans on the clock and failure ideas of its chapter 8, "The Trouble with Distributed Systems", which [15.17](../17-distributed-systems-faults-and-clocks/README.md) teaches (best read between 15.7 and this chapter). Text is paraphrased; the checker, the clocks and the simulators are our own. Every simulator here is a model: time is a counter, messages are Python objects, and randomness is seeded, so each run is reproducible.

**Origin.** Lamport introduced logical clocks and the "happened before" relation in 1978 ([Lamport 1978](#references)). Herlihy and Wing defined linearizability in 1990 ([Herlihy and Wing 1990](#references)). Brewer conjectured the trade-off now called CAP in a 2000 talk, and Gilbert and Lynch proved a precise version in 2002 ([Gilbert and Lynch 2002](#references)). Fischer, Lynch and Paterson showed in 1985 that consensus cannot be guaranteed to terminate in a purely asynchronous system if even one process may crash ([FLP 1985](#references)). Two-phase commit is described in Gray's 1978 notes on database operating systems ([Gray 1978](#references)). Lamport's Paxos (written 1989, published 1998) is the best-known early consensus algorithm ([Lamport 1998](#references)), and Viewstamped Replication ([Oki and Liskov 1988](#references)) is contemporaneous; Raft was designed in 2014 to be easier to teach and implement ([Ongaro and Ousterhout 2014](#references)).

## Why this matters

A training coordinator must be run by exactly one process; two coordinators both assign the same shards and both write the same checkpoint. A model registry promotes a model to "production" only if no other model holds that stage, and two promotions racing each other need a compare-and-set that every node agrees on. A feature store writes to two shards and a crash between the writes leaves half a row. Behind all of these sits the same small set of ideas: what it means for a replicated system to behave like one copy (linearizability), what you give up to get it (availability under a partition, latency), how nodes agree on one order or one decision (consensus), and why the cheap protocol for "all or nothing across nodes" (two-phase commit) can freeze. Kubernetes keeps its cluster state in etcd and etcd runs Raft; ZooKeeper and Consul play similar roles. If you operate ML infrastructure you depend on these systems, and knowing exactly what they promise is how you avoid two leaders and lost promotions.

## Intuition

Alice writes `x = 1` and is told it succeeded. A moment later Bob, who heard about it from Alice, reads `x` from another replica and sees the old value. No single copy of a variable would do that. The replicated system "looked like one copy" only if every read after a completed write sees that write or a later one. That recency promise is **linearizability**.

Now compare two promises about a database of many transactions. **Serializability** says the result equals some one-at-a-time order of the transactions, with no constraint on which order. **Linearizability** is about a single object and real time: once a write completes, later reads see it. A system can have one without the other. A serializable database may run Bob's read-only transaction "before" Alice's write even though Alice's finished first, and nothing is violated. A linearizable register says nothing about multi-object invariants such as write skew. Having both at once is called **strict serializability**.

Getting linearizability across replicas costs coordination, and coordination fails or slows when the network misbehaves. So the next questions are practical. Can all nodes agree on the order of writes (total order broadcast)? Can they agree on one value or one decision (consensus)? And what happens when the one node orchestrating the agreement dies (two-phase commit versus Raft)?

## The idea, precisely

### Linearizability

A **history** is a list of operations, each with a call time (the client sent it) and a response time (the client got the answer). Two operations **overlap** if neither responded before the other was called. A history of a read/write register is **linearizable** if there is a total order of its operations such that

1. the order is a legal run of a single register: every read returns the value of the most recent write before it in the order (or the initial value), and
2. the order respects real time: if operation a responded before operation b was called, a comes before b.

Think of each operation as taking effect at one instant, its linearization point, somewhere between its call and its response. Overlapping operations may be ordered either way, but once any read has returned a value, no later read may return an older one. An operation with no response (a timeout, a crash) may have taken effect at any time after its call, or never.

Checking linearizability of a register history is NP-complete in general ([Gibbons and Korach 1997](#references)), so a checker is a search: pick an operation that nothing else must precede, apply it to the register, recurse, and backtrack on a dead end. Memoising on (set of placed operations, register value) keeps it fast for the dozen operations a person can inspect. Production checkers such as Jepsen's Knossos or Porcupine use the same idea with more engineering (see the references).

Weaker neighbours drop the real-time rule. **Sequential consistency** keeps only each client's own order. The "any order" check keeps nothing, which is what serializability of single operations amounts to. Every linearizable history is sequentially consistent, and every sequentially consistent one passes the any-order check; the converses fail.

### CAP, stated precisely

The CAP theorem is often quoted as "pick two of consistency, availability, partition tolerance". That wording is misleading: partitions are not optional, they happen. The precise statement of Gilbert and Lynch: in an asynchronous network that can lose messages, no implementation of a read/write register can be both **linearizable** and **available**, where available means that every request received by a non-failed node eventually gets a response. So the choice only arises during a partition: refuse some requests (CP) or answer them with possibly stale data (AP). When the network is healthy you can have both. The theorem says nothing about latency, about weaker consistency models than linearizability, or about transactions, and calling a whole database "CP" or "AP" is a simplification: many systems are neither under all settings.

### Ordering, causality and Lamport clocks

Event a **happened before** event b (a → b) if a and b are on the same process with a first, or a is the sending of a message and b its receipt, or a → c → b for some c. Two events with no such chain are **concurrent**. Physical clocks on different machines drift and cannot order events reliably, so we use counters.

A **Lamport clock** is one integer per process. Increment it on every event; stamp each message with it; on receipt, set it to max(own, stamp) + 1. Then a → b implies L(a) < L(b). The converse is false: a smaller timestamp does not mean "happened before". Breaking ties by process name gives a **total order** (L, process) that is consistent with causality. A **vector clock** keeps one counter per process and merges componentwise by max; then a → b holds exactly when V(a) ≤ V(b) componentwise and V(a) ≠ V(b), so it can also detect concurrency, at the cost of a vector per event (the version vectors of [15.5](../05-replication/README.md) are the same idea).

A total order alone is not enough for a database. To decide "my username request is the first for this name" a node must know no earlier request is still in flight, which needs the order to be known **when** it is decided, not afterwards.

### Where linearizability matters, and how systems provide it

Three places where a system needs it:

- **Locks and leader election.** Everyone must agree on who holds the lock. If two nodes believe they do, you have two leaders. Coordination services (below) exist to give this one linearizable answer.
- **Uniqueness constraints.** Two users claiming the same username, or two files at one path, must see each other: effectively a linearizable compare-and-set.
- **Cross-channel timing dependencies.** A web server saves a file in a replicated store and puts a "process it" message on a queue. The queue is a second channel that the store cannot see: the worker may receive the message before replication has delivered the file, and finds the old file or none. Without the recency guarantee, the system has a race. Step 9 measures it.

How well do replication schemes provide it?

| Replication | Linearizable? |
| --- | --- |
| Single-leader | Potentially, if reads go to the leader (or to synchronously updated followers) and failover is clean; a node that wrongly believes it is the leader, or a read from a lagging follower, breaks it |
| Consensus (Raft, Paxos, Zab) | Yes; this is what ZooKeeper and etcd provide |
| Multi-leader | No: writes are accepted concurrently on several nodes and replicated asynchronously |
| Leaderless (Dynamo style) | Usually not, even with strict quorums: variable network delays allow the counterexample of Step 10 |

Leaderless quorums can be made linearizable for reads and writes of one value at some cost: a reader performs read repair synchronously before returning, and a writer first reads a quorum for the latest version before writing. Step 10 shows the read-repair half. A compare-and-set needs consensus.

**The cost.** Linearizability is not free. The CAP trade-off of this chapter says it gives up availability under a partition. It also costs latency: Attiya and Welch proved that the response time of reads and writes in a linearizable memory has a lower bound proportional to the uncertainty of network delays ([Attiya and Welch 1994](#references)), so there is no algorithm, only a trade. The same appears inside a machine: memory on a multi-core CPU is not linearizable, because each core has its own cache and store buffer. That is a speed choice, not a fault-tolerance one, which tells you that linearizable-everywhere is expensive even without a network. Across datacenters it is why a geo-replicated database usually offers it for some operations only: with a single leader far away every write pays the round trip, and with multi-leader replication you give it up.

### Causal consistency, and ids that ignore causality

Linearizability is a **total** order of operations; causality gives only a **partial** one. Operations that are not causally related are concurrent, and a system can say nothing about their order. Every linearizable system preserves causality; the converse is false, and many systems that need only causal order can avoid the cost of linearizability. **Causal consistency** is the strongest model known that does not slow down because of network delays and stays available during a partition ([Mahajan et al. 2011](#references)). It is implemented by tracking dependencies: a replica holds back (buffers) a write until the writes it depends on are visible, using something like the vector clocks of Step 5. Step 11 builds this.

A related trap is the **sequence number generator**. A single counter gives each operation a unique, increasing id consistent with causality, but is a bottleneck. To scale, each of several nodes may hand out its own ids (node A the odd numbers, node B the even ones, or each takes blocks of ids at a time). The ids are unique, but they are not consistent with causality: the node that issues fewer ids lags behind, so an operation that happened later can get a smaller id. Lamport timestamps (Step 5) fix this by carrying the largest counter seen on every message. Step 12 counts the inversions.

### Total order broadcast and consensus

**Total order broadcast** delivers every message to every node, reliably and in the same order everywhere. It is exactly what a replicated state machine needs: if all replicas apply the same commands in the same order, they stay identical. It is equivalent to **consensus**, in which nodes propose values and must satisfy four properties: *uniform agreement* (no two nodes decide differently), *integrity* (a node decides at most once), *validity* (the decided value was proposed by someone), and *termination* (every non-crashed node eventually decides). A sequence of consensus rounds yields total order broadcast, and total order broadcast yields consensus (everyone decides on the first delivered proposal). It also makes a linearizable compare-and-set easy: append the operation to the log and apply the log in order. That is why lock services, leader election and unique-name constraints all reduce to consensus.

Timestamp-based total order broadcast (Step 6 below) needs every node to answer, so one crashed node stops everyone. Termination while tolerating crashes is the hard part. The FLP result says no deterministic algorithm can guarantee it in a fully asynchronous network. Practical algorithms (Paxos, Raft, Zab, Viewstamped Replication) stay safe always and make progress only when timing behaves, using timeouts or randomness to elect a leader. They need a majority of nodes alive: with n = 2f + 1 nodes they tolerate f crashes.

### Two-phase commit

To commit one transaction across several nodes, a **coordinator** asks each participant in phase 1 ("prepare": can you commit?). A participant that answers yes has made its changes durable and **promised** to commit if told to; it can no longer abort on its own and is **in doubt**. If everyone said yes, the coordinator writes its decision (commit) to its log, which is the commit point, and sends it in phase 2; if anyone said no, the decision is abort. The coordinator's log is the single source of truth. If it dies after the participants voted yes and before they hear the decision, they are stuck holding locks, unable to commit or abort, until it comes back. That is the **blocking** problem. Participants can ask each other (cooperative termination), which helps unless every one of them is merely prepared. Consensus-based commit protocols avoid the single point of failure by replicating the coordinator's decision with consensus ([Gray and Lamport 2006](#references)); Google's Spanner runs two-phase commit across groups that are each replicated with Paxos ([Corbett et al. 2012](#references)).

### Distributed transactions in practice

Two kinds are worth separating. **Database-internal** distributed transactions run among the nodes of one database (VoltDB, MySQL Cluster, Spanner): all nodes run the same software, which can optimise the protocol. **Heterogeneous** distributed transactions span different technologies, such as two databases or a database and a message broker. They are harder and are what **XA** (X/Open XA, from 1991) standardises: a C API through which the transaction coordinator, a library inside the application, talks to the resource managers (database drivers and message-broker clients), asking each to prepare and then commit or abort.

What they buy: **exactly-once message processing**. If acknowledging a message and writing its effect to a database are one atomic commit, a crash cannot leave one done and the other not, so the message is neither lost nor processed twice (provided the side effects are all transactional too).

What they cost:

- **Locks held in doubt.** A participant that has voted yes holds its locks until it hears the decision. If the coordinator crashes, other transactions that need those rows wait. Step 13 measures it.
- **Orphaned in-doubt transactions.** After a coordinator loses its log (for example, a crash with disk loss), prepared transactions may remain that nobody can resolve. An administrator must decide by hand, a **heuristic decision**, which may break atomicity.
- **A stateful coordinator.** It is usually inside the application server, so the server holds the decision log; this is why the application is no longer stateless and why its failure blocks others.
- **Lowest common denominator.** XA cannot detect deadlocks across systems or support serializable snapshot isolation across them, and the coordinator is a single point of failure unless it is replicated, which most XA setups do not do.
- **Fragility.** Anything that is part of a transaction can stop it, so failures of one system are amplified across the others.

This is a reason many designs avoid distributed transactions and use sagas, idempotent consumers or a log ([15.12](../12-architecture-styles/README.md), [15.19](../19-dataflow-and-correctness/README.md)).

### Raft in one page

Raft makes a cluster of n nodes agree on one log. Time is divided into numbered **terms**. Each node is a follower, a candidate or a leader.

- A follower that hears nothing from a leader for a random **election timeout** becomes a candidate: it increments its term, votes for itself and sends RequestVote to everyone.
- A node grants **one vote per term**, and only to a candidate whose log is **at least as up to date** as its own (higher last term, or same last term and at least as long). A candidate with votes from a majority becomes leader.
- The leader sends AppendEntries, both as heartbeats and to replicate log entries. A follower accepts entries only if its log matches the leader's at the preceding index (the consistency check); otherwise the leader steps its pointer back for that follower and retries, overwriting any conflicting suffix.
- An entry is **committed** when the leader of its term has stored it on a majority. The leader tells followers the commit index and everyone applies committed entries in order.
- Any message with a higher term makes the receiver adopt the term and become a follower. That is how an old leader on the wrong side of a partition steps down.

Five safety properties must always hold ([Ongaro and Ousterhout 2014](#references), Fig. 3). **Election safety**: at most one leader per term (each node votes once per term, and a majority is needed). **Leader append-only**: a leader never overwrites or deletes entries in its own log, it only appends. **Leader completeness**: a leader's log contains every entry committed in earlier terms (the vote rule plus majority intersection). **Log matching**: if two logs have an entry with the same index and term, they agree on everything before it. **State machine safety**: no two nodes commit different entries at the same index. Liveness is not guaranteed in theory but holds in practice because randomised timeouts make split votes rare.

### Coordination services

ZooKeeper, etcd and Consul are small, replicated, consensus-backed stores that applications use for the pieces that need one agreed answer. They hold a modest amount of data in memory, replicated by consensus (Zab, Raft). Features that matter:

- **Linearizable atomic operations**: compare-and-set is enough to build a lock, and only one contender wins.
- **A total order of operations**: every change gets an increasing transaction id (ZooKeeper's `zxid`), which doubles as a **fencing token** that a resource can check to reject a stale lock holder ([15.17](../17-distributed-systems-faults-and-clocks/README.md)).
- **Failure detection**: a client holds a **session** kept alive by heartbeats; when the session times out, its **ephemeral nodes** are deleted.
- **Change notifications**: a client **watches** a node and is told when it changes, which avoids polling.

With these, applications get leader election (the holder of the lowest sequence number leads), rebalancing (assigning partitions to nodes, reassigning when a node dies), and **service discovery** (instances register ephemeral nodes; clients list them), without writing their own consensus. Membership services are the closely related use: deciding which nodes are alive and part of the cluster, which with unreliable timeouts is itself a consensus problem. Step 14 builds all three recipes on a single-copy simulator, which stands in for the replicated store.

## Build it

The code is in [`src/linearizability_check.py`](src/linearizability_check.py), [`src/replicated_register.py`](src/replicated_register.py), [`src/logical_clocks.py`](src/logical_clocks.py), [`src/two_phase_commit.py`](src/two_phase_commit.py), [`src/raft_sim.py`](src/raft_sim.py) and [`src/coordination_sim.py`](src/coordination_sim.py).

### Step 1: a linearizability checker

Each operation is `(client, kind, argument or result, call time, response time)`. We check five small histories. `INF` as the response time means no response ever came.

```python
from linearizability_check import INF, cas, check, describe, is_linearizable, read, write

histories = {
    "write, then a stale read": [write("alice", 1, 0, 4), read("bob", None, 5, 6)],
    "read overlaps the write": [write("alice", 1, 0, 6), read("bob", None, 1, 2), read("carol", 1, 3, 4)],
    "reads go back in time": [write("alice", 1, 0, 10), read("bob", 1, 1, 2), read("carol", None, 3, 4)],
    "two compare-and-set winners": [cas("alice", None, 1, True, 0, 5), cas("bob", None, 2, True, 0, 5)],
    "write lost its response": [write("alice", 1, 0, INF), read("bob", 1, 5, 6)],
}
for name, h in histories.items():
    order = check(h)
    print(f"{name:<28} linearizable: {order is not None}")
    if order:
        print("   one valid order:", " , ".join(f"{o.client}:{o.kind}" for o in order))
print()
print(describe(histories["write, then a stale read"]))
```

```text
write, then a stale read     linearizable: False
read overlaps the write      linearizable: True
   one valid order: bob:read , alice:write , carol:read
reads go back in time        linearizable: False
two compare-and-set winners  linearizable: False
write lost its response      linearizable: True
   one valid order: alice:write , bob:read

  alice     0 .. 4           write(1)
  bob       5 .. 6           read() -> None
```

The first history is the Alice and Bob story. Bob's read starts after Alice's write has returned, so any valid order puts the write first, and then the read must return 1, not the initial value (printed as `None`). In the second, Bob's read overlaps the write, so it can be placed before the write takes effect; Carol's later read sees 1. In the third, once Bob has seen 1 no later read may see the old value, even though the write is still running. In the fourth, two compare-and-set operations both claim to have changed `None` to something: whichever went second would have failed, so no order works. In the fifth the write never got a response, but Bob saw its value, so it must have taken effect before his read.

### Step 2: linearizable, sequentially consistent, or merely serializable

The same stale read, under the three rules. The second history has one client see a value and then go back to the old one, which fails even the sequential rule; the third is not a legal register run at all.

```python
cases = {
    "write, then a stale read by another client": [write("alice", 1, 0, 4), read("bob", None, 5, 6)],
    "the same client reads 1 then None": [write("alice", 1, 0, 1), read("bob", 1, 2, 3), read("bob", None, 4, 5)],
    "a read of a value nobody wrote": [write("alice", 1, 0, 1), read("bob", 7, 2, 3)],
}
print(f"{'history':<45}{'linearizable':>13}{'sequential':>12}{'any order':>11}")
for name, h in cases.items():
    row = [check(h, mode=m) is not None for m in ("linearizable", "sequential", "any_order")]
    print(f"{name:<45}{row[0]!s:>13}{row[1]!s:>12}{row[2]!s:>11}")
```

```text
history                                       linearizable  sequential  any order
write, then a stale read by another client           False        True       True
the same client reads 1 then None                    False       False       True
a read of a value nobody wrote                       False       False      False
```

Row one is the textbook difference: bob's stale read is fine if the database may order bob's read before alice's write, which is all that serializability of single operations asks. Row two shows that sequential consistency still forbids a single client's view from going backwards; the any-order rule does not even care about that. Row three fails every rule, because it is not a legal register at all.

### Step 3: can we trust the checker?

A checker that is wrong is worse than none. Our search is cross-checked against the dumbest possible implementation, which tries every permutation. We generate random histories that are linearizable by construction (a hidden order is run on a real register, and each operation gets a call before and a response after its hidden instant), corrupt one read in most of them, and compare verdicts in all three modes.

```python
import random
from linearizability_check import brute_force_check, corrupt_one_read, random_linearizable_history

rng = random.Random(0)
agree = linearizable = total = 0
for _ in range(200):
    h = random_linearizable_history(rng, rng.randint(2, 6))
    if rng.random() < 0.7:
        h = corrupt_one_read(rng, h)
    for mode in ("linearizable", "sequential", "any_order"):
        fast = check(h, mode=mode) is not None
        slow = brute_force_check(h, mode=mode)
        agree += fast == slow
        total += 1
        linearizable += fast and mode == "linearizable"
print(f"{agree} of {total} verdicts agree with brute force; {linearizable} of 200 histories were linearizable")
```

```text
600 of 600 verdicts agree with brute force; 117 of 200 histories were linearizable
```

### Step 4: CAP as an experiment

Three replicas, `n0`, `n1` and `n2`. A partition separates `n0` from the other two. Alice writes 1 through `n1`; then Bob, who is on the isolated side, reads from `n0`. The CP design needs a majority of replicas to serve any request. The AP design answers from whatever copy the node has and merges after the partition heals (here: highest version wins, so a write made concurrently on the other side can be silently lost).

```python
from replicated_register import PartitionedRegister, Unavailable

for mode in ("cp", "ap"):
    reg = PartitionedRegister(mode, n=3, initial=0)
    reg.partition({0}, {1, 2})
    reg.write("alice", 1, 1)
    try:
        seen = reg.read("bob", 0)
    except Unavailable as e:
        seen = f"refused ({e})"
    print(f"{mode}: bob reads {seen!s:<44} linearizable so far: {is_linearizable(reg.history, initial=0)}")
    reg.heal()
    print(f"    after healing, bob reads {reg.read('bob', 0)}; linearizable: {is_linearizable(reg.history, initial=0)}")
```

```text
cp: bob reads refused (node 0 is in a minority partition)  linearizable so far: True
    after healing, bob reads 1; linearizable: True
ap: bob reads 0                                            linearizable so far: False
    after healing, bob reads 1; linearizable: False
```

The CP register kept its promise by turning Bob away: his side of the partition is unavailable, which is exactly what the theorem permits. The AP register answered every request, so it handed Bob the old value after Alice's write had completed, and the checker rejects the history. Both are reasonable engineering choices. For a lock service or a registry of which model is in production, refusing is right. For a shopping-cart-like or metrics-like workload, a stale answer may be fine, and some applications go further and reconcile conflicts (see the version vectors of [15.5](../05-replication/README.md)).

### Step 5: Lamport clocks and vector clocks

A scripted run with three processes: A does a local event and sends a message to B; B receives it and sends a message to C; independently C does a local event and then receives B's message.

```python
from logical_clocks import run_script, total_order, vector_before

script = [("local", "a1", "A"), ("send", "a2", "A", "m1"), ("recv", "b1", "B", "m1"),
          ("local", "c1", "C"), ("send", "b2", "B", "m2"), ("recv", "c2", "C", "m2")]
events = run_script(["A", "B", "C"], script)
print(f"{'event':<6}{'process':<9}{'Lamport':>8}   vector (A, B, C)")
for label, e in events.items():
    print(f"{label:<6}{e['proc']:<9}{e['lamport']:>8}   {tuple(e['vector'].values())}")
print("total order:", " < ".join(total_order(events)))
c1, b1 = events["c1"], events["b1"]
print("c1 vs b1: Lamport", c1["lamport"], "<", b1["lamport"],
      "| c1 -> b1?", vector_before(c1["vector"], b1["vector"]),
      "| b1 -> c1?", vector_before(b1["vector"], c1["vector"]))
```

```text
event process   Lamport   vector (A, B, C)
a1    A               1   (1, 0, 0)
a2    A               2   (2, 0, 0)
b1    B               3   (2, 1, 0)
c1    C               1   (0, 0, 1)
b2    B               4   (2, 2, 0)
c2    C               5   (2, 2, 2)
total order: a1 < c1 < a2 < b1 < b2 < c2
c1 vs b1: Lamport 1 < 3 | c1 -> b1? False | b1 -> c1? False
```

The Lamport timestamps never contradict causality: along the chain a1, a2, b1, b2, c2 they strictly increase. But `c1` has the smaller timestamp than `b1` even though the two events are concurrent: neither can have influenced the other. Only the vector clocks tell us that, since neither vector is componentwise below the other. The total order is a consistent choice among the orders that fit causality, and every process computes the same one.

### Step 6: total order broadcast from timestamps

Four nodes each broadcast three messages over a network with random delays (FIFO between each pair of nodes). Each message carries a Lamport timestamp; every receiver acknowledges, and a node delivers its smallest queued message once it has heard something with a larger stamp from every other node.

```python
from logical_clocks import simulate_total_order_broadcast

names = ["n0", "n1", "n2", "n3"]
messages = {n: [f"{n}/{k}" for k in range(3)] for n in names}
out = simulate_total_order_broadcast(names, messages, seed=0)
print("delivery order at n0:", [p for _, _, p in out["n0"]])
print("same at every node:", all(out[n] == out["n0"] for n in names))
same = sum(all(o[n] == o["n0"] for n in names)
           for o in (simulate_total_order_broadcast(names, messages, seed=s) for s in range(100)))
print(f"identical sequences at all four nodes in {same} of 100 random networks")
```

```text
delivery order at n0: ['n0/0', 'n1/0', 'n2/0', 'n3/0', 'n0/1', 'n1/1', 'n2/1', 'n3/1', 'n0/2', 'n1/2', 'n2/2', 'n3/2']
same at every node: True
identical sequences at all four nodes in 100 of 100 random networks
```

The sequence is the same at every node, however the network reorders messages across different senders, which is what a replicated state machine needs. The price: a node needs to hear from every other node before it can deliver anything, so if one node is silent the whole group waits. Real systems tolerate crashes by replacing "everybody" with "a majority" and electing a leader, which leads to Raft.

### Step 7: two-phase commit and its blocking failure

Three participants, all voting yes. We crash the coordinator at each point in the protocol and ask what the participants can work out on their own.

```python
from two_phase_commit import cooperative_termination, run_two_phase_commit

votes = {"p1": True, "p2": True, "p3": True}
runs = [("no crash", None, None), ("crash before prepare", "before_prepare", None),
        ("crash after votes, no decision logged", "after_votes", None),
        ("decision logged, reached p1 only", "after_decision", 1),
        ("decision logged, reached nobody", "after_decision", 0)]
for label, crash, reach in runs:
    out = run_two_phase_commit(votes, crash, reach)
    decision, why = cooperative_termination(out.states)
    print(f"{label:<40} states={list(out.states.values())}")
    print(f"{'':<40} peers can decide: {decision}  ({why})")
no = run_two_phase_commit({"p1": True, "p2": False, "p3": True})
print("one 'no' vote:", list(no.states.values()))
```

```text
no crash                                 states=['committed', 'committed', 'committed']
                                         peers can decide: commit  (a peer already committed)
crash before prepare                     states=['init', 'init', 'init']
                                         peers can decide: abort  (a peer never voted, so the coordinator cannot have decided commit)
crash after votes, no decision logged    states=['prepared', 'prepared', 'prepared']
                                         peers can decide: None  (all participants are prepared and the decision is unknown: blocked until the coordinator returns)
decision logged, reached p1 only         states=['committed', 'prepared', 'prepared']
                                         peers can decide: commit  (a peer already committed)
decision logged, reached nobody          states=['prepared', 'prepared', 'prepared']
                                         peers can decide: None  (all participants are prepared and the decision is unknown: blocked until the coordinator returns)
one 'no' vote: ['aborted', 'aborted', 'aborted']
```

Two rows are the problem. If the coordinator dies after collecting the votes and before logging a decision, or after logging it and before telling anyone, every participant is prepared and nobody knows what was decided. They cannot commit, because the coordinator might have decided abort. They cannot abort, because it might have decided commit and told someone who has already acted on it. They hold their locks and wait for the coordinator's disk to come back. When the coordinator restarts it can resolve things from its own log (a missing decision means abort), but until then the data touched by the transaction is stuck. Two further facts matter. First, the crash before prepare is harmless: nobody has promised anything. Second, in the "reached p1 only" row p1's committed state is evidence the decision was commit, so the others can finish; the protocol blocks only in the worst case, but that case is what you plan for.

### Step 8: Raft elections, partitions and safety

The simulator in [`src/raft_sim.py`](src/raft_sim.py) runs five nodes in discrete ticks. First, how long does the first election take, and what do randomised timeouts buy? We run 200 seeds with timeouts drawn uniformly from 10 to 20 ticks and message delays of 1 to 3 ticks, and then run a cluster in which every timeout is exactly 15 ticks and every delay exactly 1.

```python
import statistics
from raft_sim import Cluster, chaos_run

times = [Cluster(seed=s).run_until_leader() for s in range(200)]
print("first leader elected at tick: median", statistics.median(times), "| 95th percentile",
      sorted(times)[int(0.95 * len(times)) - 1], "| max", max(times))
same = Cluster(seed=1, timeout=(15, 15), delay=(1, 1))
print("identical timeouts: leader after 300 ticks?", same.run_until_leader(300), "| term reached:",
      max(n.term for n in same.nodes))
```

```text
first leader elected at tick: median 15.0 | 95th percentile 25 | max 34
identical timeouts: leader after 300 ticks? None | term reached: 20
```

With identical timeouts all five nodes time out in the same tick, each votes for itself, each refuses the others, and the cycle repeats: safety is never violated, but the cluster never makes progress. Raft escapes FLP by assuming the network is usually timely (election timeouts much longer than the broadcast time); randomised timeouts make repeated split votes unlikely once it is, but in a truly asynchronous run Raft can still fail to elect a leader forever.

Now a scenario with a crash and a partition. We elect a leader, commit an entry, crash the leader, and let a new one take over; then we isolate the new leader alone on one side of a partition, hand it an entry it cannot commit, and heal.

```python
def show(c, title):
    print(title)
    for n in c.nodes:
        state = "down" if not n.alive else n.role
        log = " ".join(f"{t}:{cmd}" for t, cmd in n.log)
        print(f"  node {n.id} {state:<9} term {n.term}  commit {n.commit}  log [{log}]")

c = Cluster(seed=7)
c.run_until_leader()
first = c.leader()
c.submit("A")
c.run(30)
print(f"leader is node {first}, term {c.nodes[first].term}")
c.crash(first)
c.run(60)
second = c.leader()
show(c, f"after crashing node {first}: new leader is node {second}")
c.restart(first)
c.submit("B")
c.run(40)
show(c, f"node {first} restarted and rejoined as a follower")
c.partition({second}, set(range(5)) - {second})
c.submit("C")                         # accepted by the isolated leader, cannot reach a majority
c.run(80)
show(c, f"partition: node {second} alone with entry C; the majority side elected {c.leader()}")
c.heal()
c.run(60)
show(c, "after healing: C was never committed and is gone")
print("safety violations:", c.violations)
```

```text
leader is node 4, term 1
after crashing node 4: new leader is node 2
  node 0 follower  term 2  commit 3  log [1:noop 1:A 2:noop]
  node 1 follower  term 2  commit 3  log [1:noop 1:A 2:noop]
  node 2 leader    term 2  commit 3  log [1:noop 1:A 2:noop]
  node 3 follower  term 2  commit 3  log [1:noop 1:A 2:noop]
  node 4 down      term 1  commit 2  log [1:noop 1:A]
node 4 restarted and rejoined as a follower
  node 0 follower  term 2  commit 4  log [1:noop 1:A 2:noop 2:B]
  node 1 follower  term 2  commit 4  log [1:noop 1:A 2:noop 2:B]
  node 2 leader    term 2  commit 4  log [1:noop 1:A 2:noop 2:B]
  node 3 follower  term 2  commit 4  log [1:noop 1:A 2:noop 2:B]
  node 4 follower  term 2  commit 4  log [1:noop 1:A 2:noop 2:B]
partition: node 2 alone with entry C; the majority side elected 4
  node 0 follower  term 3  commit 5  log [1:noop 1:A 2:noop 2:B 3:noop]
  node 1 follower  term 3  commit 5  log [1:noop 1:A 2:noop 2:B 3:noop]
  node 2 leader    term 2  commit 4  log [1:noop 1:A 2:noop 2:B 2:C]
  node 3 follower  term 3  commit 5  log [1:noop 1:A 2:noop 2:B 3:noop]
  node 4 leader    term 3  commit 5  log [1:noop 1:A 2:noop 2:B 3:noop]
after healing: C was never committed and is gone
  node 0 follower  term 3  commit 5  log [1:noop 1:A 2:noop 2:B 3:noop]
  node 1 follower  term 3  commit 5  log [1:noop 1:A 2:noop 2:B 3:noop]
  node 2 follower  term 3  commit 5  log [1:noop 1:A 2:noop 2:B 3:noop]
  node 3 follower  term 3  commit 5  log [1:noop 1:A 2:noop 2:B 3:noop]
  node 4 leader    term 3  commit 5  log [1:noop 1:A 2:noop 2:B 3:noop]
safety violations: []
```

Entries are written `term:command`, and `noop` is the entry a new leader appends at the start of its term so that it can commit entries from older terms. Read the logs. After the crash the new leader has the committed entry A. The old leader rejoins as a follower and learns the new term. In the partition, the isolated node keeps believing it is leader and appends C, but a majority is out of reach, so C never commits; the majority side elects a new leader in a higher term, and when the network heals the old leader sees the higher term, steps down, and its uncommitted C is overwritten by the log of the new leader. A client that was told "accepted" for C by the old leader never got a commit acknowledgement, which is the point of waiting for it.

Last, the safety properties. The simulator checks them every tick (election safety, leader append-only, leader completeness and state machine safety every tick, and log matching every ten ticks). We run 200 chaotic executions (random crashes, restarts, partitions, healings and client commands) and then the same executions with the vote rule broken: a node grants its vote without comparing logs.

```python
safe = [chaos_run(s) for s in range(200)]
broken = [chaos_run(s, unsafe_vote=True) for s in range(200)]
print("correct Raft: executions with a violation:", sum(bool(c.violations) for c in safe), "of 200")
print("without the log check: executions with a violation:", sum(bool(c.violations) for c in broken), "of 200")
print("example:", next(c.violations[0] for c in broken if c.violations))
print("entries committed per correct run: median", statistics.median(len(c.committed) for c in safe),
      "max", max(len(c.committed) for c in safe))
```

```text
correct Raft: executions with a violation: 0 of 200
without the log check: executions with a violation: 133 of 200
example: t=290: leader 2 (term 8) lacks committed entry 35
entries committed per correct run: median 47.0 max 74
```

The correct protocol never violates a property even though the environment is hostile, and the check is not vacuous: removing one line of the voting rule makes a large share of the same executions lose committed entries or elect leaders that lack them. That is the lesson of the vote rule. A majority of nodes holds every committed entry, any new leader needs a majority of votes, so some voter holds the entry, and a voter refuses a candidate whose log is behind its own.

### Step 9: a race through a side channel

A web server stores an uploaded file on the leader of an asynchronously replicated store, then puts "resize it" on a queue. The worker reads from a random replica after a random queue delay. Follower lag has mean 0.5 s and queue delay mean 0.2 s (exponential, seeded). Three designs: read any replica; read the leader; read a replica but only once it has applied the write's log position (carried in the message).

```python
from replicated_register import upload_race

print(f"{'worker reads':<28} {'jobs that found no file':>24} {'mean extra wait (s)':>20}")
for label, fix in [("any replica", None), ("the leader", "leader"), ("replica at write position", "position")]:
    r = upload_race(10_000, lag_mean=0.5, queue_delay_mean=0.2, seed=0, fix=fix)
    print(f"{label:<28} {r['failures']:>24} {r['mean_wait']:>20.3f}")
```

Expected output:

```text
worker reads                  jobs that found no file  mean extra wait (s)
any replica                                      3546                0.000
the leader                                          0                0.000
replica at write position                           0                0.170
```

About half the jobs read a follower, and for these two exponential delays the queue message beats replication with probability 5/7, so about 36% of all jobs find no file. Reading the leader removes the failures at the cost of load on the leader; reading a follower at the write's position removes them too, and the price is the waiting time shown (averaged over all jobs), which is how far the message was ahead of replication.

### Step 10: quorums are not linearizable, and read repair that is

Three replicas, w = r = 2, so w + r > n. A write of `"new"` reaches replica 0 at once but replicas 1 and 2 only at time 10, so it is still in flight. Reader A asks replicas 0 and 1 at time 2 and sees `"new"`. Reader B asks replicas 1 and 2 at time 4, after A has returned, and sees the old value. The checker of Step 1 judges it.

```python
from linearizability_check import describe, is_linearizable
from replicated_register import quorum_counterexample, random_quorum_history

for repair in (False, True):
    reg = quorum_counterexample(read_repair=repair)
    print(f"read repair {repair}: linearizable = {is_linearizable(reg.history)}")
    print(describe(reg.history))
print()
for repair in (False, True):
    bad = sum(not is_linearizable(random_quorum_history(s, repair)) for s in range(300))
    print(f"300 random histories, read repair {repair}: {bad} not linearizable")
```

Expected output:

```text
read repair False: linearizable = False
  writer    0 .. 10          write(new)
  A         2 .. 3           read() -> new
  B         4 .. 5           read() -> None
read repair True: linearizable = True
  writer    0 .. 10          write(new)
  A         2 .. 3           read() -> new
  B         4 .. 5           read() -> new

300 random histories, read repair False: 13 not linearizable
300 random histories, read repair True: 0 not linearizable
```

The quorum overlap that guarantees a read meets *one* replica holding the latest *completed* write says nothing about a write that is still in progress. Reader A and reader B both overlap the write's quorum, but B started after A returned and still saw the older value. Synchronous read repair closes the gap: A writes the newest value back to the replicas it asked before returning, so any later read set of two out of three must include one of them. This simulator keeps one global version counter, which stands for the writer first reading the latest version from a quorum. It gives a linearizable register, not a compare-and-set.

### Step 11: causal consistency by buffering

A small conversation among three users: each message carries the vector clock of everything its author had seen. A replica receives the messages in a shuffled order. The naive replica shows them as they arrive; the causal one holds a message back until everything it depends on is visible.

```python
import random

from replicated_register import CausalReplica, causal_violations, make_conversation

conversation = make_conversation(seed=1)
print("conversation:", [m.text for m in conversation])
naive_bad, causal_bad, buffered_max = [], [], 0
for seed in range(200):
    order = conversation[:]
    random.Random(seed).shuffle(order)
    naive, causal = CausalReplica(causal=False), CausalReplica(causal=True)
    for m in order:
        naive.receive(m)
        causal.receive(m)
        buffered_max = max(buffered_max, len(causal.buffer))
    naive_bad.append(causal_violations(naive.visible, conversation))
    causal_bad.append(causal_violations(causal.visible, conversation))
    assert len(causal.visible) == len(conversation) and not causal.buffer      # everything is shown eventually
print("200 shuffled deliveries: replies shown before what they answer, naive:", sum(naive_bad),
      "| causal:", sum(causal_bad))
print("deliveries where the naive replica showed something too early:", sum(b > 0 for b in naive_bad), "of 200")
print("most messages the causal replica held back at once:", buffered_max)
```

Expected output:

```text
conversation: ['ana#1', 'cy#1', 'ana#2', 'ana#3', 'bo#1', 'ana#4', 'bo#2', 'ana#5', 'ana#6']
200 shuffled deliveries: replies shown before what they answer, naive: 2726 | causal: 0
deliveries where the naive replica showed something too early: 200 of 200
most messages the causal replica held back at once: 7
```

The causal replica never exposes an effect before its cause, and everything still becomes visible once the missing messages arrive. The price is delay (buffering), not availability: it never waits for a remote node, only for messages already on their way. Messages with no causal relation may still appear in different orders on different replicas, which is exactly what causal consistency allows.

### Step 12: ids from two independent counters

Node A hands out odd ids, node B even ids, and 80% of requests go to A. A client creates something and then performs a causally later operation (a reply, an edit) that may be routed to either node. Count the follow-ups that got a smaller id than the operation they follow.

```python
from replicated_register import odd_even_ids

r = odd_even_ids(seed=0, steps=200)
print(f"{r['cross_node']} of 200 follow-ups went to the other node; {r['inversions']} of 200 got a smaller id than their cause")
print("counters at the end (A is busier):", r["counters"])
```

Expected output:

```text
65 of 200 follow-ups went to the other node; 31 of 200 got a smaller id than their cause
counters at the end (A is busier): {'A': 619, 'B': 184}
```

Ids are unique, so nothing collides, but ordering by id puts about one in six effects before its cause (more when the counters have drifted far apart). A Lamport timestamp (Step 5) would not have this problem, because each message carries the largest counter its sender has seen.

### Step 13: what a coordinator outage costs

A participant has voted yes on a transaction that locks 10 of 100 rows. Other transactions arrive at about 5 per tick, each touching 2 random rows. While the coordinator is down, any that touches a locked row must wait.

```python
from two_phase_commit import blocked_during_outage

print(f"{'outage (ticks)':>14} {'arrived':>8} {'blocked':>8} {'blocked per tick':>17}")
for ticks in (50, 100, 200, 400, 800):
    r = blocked_during_outage(ticks, arrivals_per_tick=5, n_rows=100, locked_rows=10, rows_per_txn=2, seed=1)
    print(f"{ticks:>14} {r['arrived']:>8} {r['blocked']:>8} {r['blocked'] / ticks:>17.2f}")
from math import comb
p_hit = 1 - comb(90, 2) / comb(100, 2)
print(f"expected: 5 x P(a transaction touches a locked row) = 5 x {p_hit:.3f} = {5 * p_hit:.2f} per tick")
```

Expected output:

```text
outage (ticks)  arrived  blocked  blocked per tick
            50      269       47              0.94
           100      517       85              0.85
           200     1019      186              0.93
           400     2024      378              0.94
           800     4071      801              1.00
expected: 5 x P(a transaction touches a locked row) = 5 x 0.191 = 0.95 per tick
```

The number of blocked transactions grows in proportion to the outage, about one per tick here, and these are only the direct victims: a blocked transaction may itself hold other locks, so the pile-up spreads. Hence the advice to keep distributed transactions short, to replicate the coordinator, and to avoid them where a log or a saga will do.

### Step 14: a coordination service

`coordination_sim.py` holds a single store with sessions, ephemeral and sequential nodes and one-shot watches. Four workers elect a leader with ephemeral sequential nodes (each watches only its predecessor). We then let the leader's session expire, and later the next leader's.

```python
from coordination_sim import (CoordinationService, LeaderElection, assign_partitions, discover,
                              register_worker)

svc = CoordinationService(session_timeout=10)
sessions = [svc.open_session(now=0) for _ in range(4)]
candidates = [LeaderElection(svc, s, f"node-{i}") for i, s in enumerate(sessions)]

def leaders():
    return [c.name for c in candidates if c.holds_leadership()]

print("t=0   leader:", leaders(), "| fencing tokens:", [c.token for c in candidates])
for i in (1, 2, 3):
    svc.heartbeat(sessions[i], now=8)                     # node-0 goes silent
print("t=12  expired sessions:", svc.tick(now=12), "| leader:", leaders(),
      "| node-0 still believes it leads:", candidates[0].is_leader)
for i in (2, 3):
    svc.heartbeat(sessions[i], now=15)
svc.tick(now=21)                                          # node-1 silent since t=8
print("t=21  leader:", leaders(), "| token:", candidates[2].token)

workers = {}
for name in ("w1", "w2", "w3"):
    workers[name] = svc.open_session(now=21)
    register_worker(svc, workers[name], name, f"10.0.0.{name[-1]}:9000")
print("discovery:", sorted(discover(svc)))
print("assignment of 7 partitions:", assign_partitions(svc, 7))
for name in ("w1", "w3"):
    svc.heartbeat(workers[name], now=28)                  # w2 went silent at t=21
svc.tick(now=33)
print("after w2's session expired:", sorted(discover(svc)))
print("reassignment:", assign_partitions(svc, 7))
```

Expected output:

```text
t=0   leader: ['node-0'] | fencing tokens: [1, 2, 3, 4]
t=12  expired sessions: [1] | leader: ['node-1'] | node-0 still believes it leads: True
t=21  leader: ['node-2'] | token: 3
discovery: ['w1', 'w2', 'w3']
assignment of 7 partitions: {'w1': [0, 3, 6], 'w2': [1, 4], 'w3': [2, 5]}
after w2's session expired: ['w1', 'w3']
reassignment: {'w1': [0, 2, 4, 6], 'w3': [1, 3, 5]}
```

At most one candidate truly holds leadership at any moment, and leadership moves to the next node as soon as the leader's session expires. The old leader still *believes* it leads (its local flag), until it hears otherwise: that is the lease problem of [15.17](../17-distributed-systems-faults-and-clocks/README.md), and the answer is the same, a **fencing token**. Here the creation `zxid` of the leader's node rises with every election, so a storage service that remembers the highest token it has seen can refuse writes from the old leader. Discovery drops the dead worker automatically because its ephemeral node is gone, and the leader re-runs the partition assignment over the remaining workers.

## Use it

We have no etcd or ZooKeeper here, but the Python standard library lets us do what Jepsen does to real databases: run real threads against a real object, record wall-clock call and response times, and give the history to the checker. A register guarded by a lock must be linearizable. A "replicated" register whose reader copy is updated 30 ms after the write is not: a read that starts right after a write returned sees the old value.

```python
import threading
import time
from linearizability_check import Op


class LockedRegister:
    """One copy of the value behind a lock: linearizable by construction."""
    def __init__(self):
        self.value, self.lock = None, threading.Lock()

    def write(self, v):
        with self.lock:
            self.value = v

    def read(self):
        with self.lock:
            return self.value


class LaggingReplica(LockedRegister):
    """Writes go to the primary; the copy that reads use is refreshed 30 ms later."""
    def __init__(self):
        super().__init__()
        self.copy = None

    def write(self, v):
        super().write(v)
        threading.Timer(0.03, lambda: setattr(self, "copy", v)).start()

    def read(self):
        return self.copy


def record(register):
    """Writer thread writes 1..3; two reader threads read repeatedly. Returns the history."""
    history, t0, lock = [], time.perf_counter(), threading.Lock()

    def log(client, kind, arg, result, call, ret):
        with lock:
            history.append(Op(client, kind, arg, result, call - t0, ret - t0))

    def writer():
        for v in (1, 2, 3):
            call = time.perf_counter(); register.write(v); log("w", "write", v, None, call, time.perf_counter())
            time.sleep(0.05)

    def reader(name):
        for _ in range(4):
            call = time.perf_counter(); v = register.read(); log(name, "read", None, v, call, time.perf_counter())
            time.sleep(0.04)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader, args=("r1",)),
               threading.Thread(target=reader, args=("r2",))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    time.sleep(0.05)               # let pending timers finish
    return history


for reg in (LockedRegister(), LaggingReplica()):
    h = record(reg)
    print(f"{type(reg).__name__:<15} operations: {len(h)}  linearizable: {is_linearizable(h)}")
```

```text
LockedRegister  operations: 11  linearizable: True
LaggingReplica  operations: 11  linearizable: False
```

The result is robust in practice here: the lagging register has several reads that land inside a 10 to 30 ms stale window (the gap between the readers' sleep grid and the writer's grid plus the 30 ms copy delay), but any real test of a real system must handle the checker's cost (it grows with concurrency) and the fact that a passing run proves nothing: it only fails to find a violation. Real-world checkers exist for exactly this purpose: Jepsen's Knossos and the Go library Porcupine take histories like these from real clusters under injected partitions and crashes. As of 2026 etcd, ZooKeeper and Consul are the usual off-the-shelf consensus services; in ML infrastructure you rarely implement consensus, you pick one of these and use its compare-and-set, lease and watch primitives correctly.

## Common mistakes

1. **"CAP means pick two of three."** Partitions are not a choice. The theorem only says that during one you must refuse some requests or accept stale reads. It also applies to linearizability specifically, not to every kind of consistency.
2. **Confusing serializability with linearizability.** One is about transactions on many objects and has no real-time rule; the other is about one object and has one. A system can promise "serializable" and still return a stale read to a client that just saw a write complete elsewhere.
3. **Using wall-clock timestamps to order events or to pick a "last write wins" winner.** Machine clocks drift and jump; the later write can get the smaller timestamp and be silently dropped. Use logical clocks, version numbers, or a consensus log.
4. **Trusting a leader that is only locally sure it is leader.** An old leader on the wrong side of a partition keeps believing it leads. Anything it does without a majority, and any lock it handed out without a fencing token that the resource checks, may be overridden. Raft's term numbers play the same role: a message from an older term is rejected.
5. **Believing two-phase commit is fault tolerant.** It guarantees atomicity, not liveness: a coordinator crash can freeze locks on every participant, which is why many systems avoid distributed transactions or replicate the coordinator with consensus.

## Summary

- Linearizability: every operation appears to take effect at one instant between its call and its response, and the order is a legal single-copy order that respects real time. It is about single objects, serializability about transactions; strict serializability is both.
- CAP precisely: with a partition, a linearizable register cannot answer every request. Choose between refusing (CP) and answering stale (AP); with a healthy network you need not.
- Lamport clocks give a total order consistent with causality, but a smaller stamp does not imply causality; vector clocks capture causality exactly and detect concurrency.
- Total order broadcast, consensus and linearizable compare-and-set are equivalent problems. Consensus needs a majority alive and, by FLP, timing assumptions (timeouts, randomness) for liveness; safety never depends on timing.
- Linearizability matters for locks, uniqueness and cross-channel timing; single-leader reads from the leader and consensus provide it, multi-leader does not, and Dynamo-style quorums need synchronous read repair to get it. It costs latency (Attiya and Welch), and even CPU memory gives it up. Causal consistency (buffer a write until its dependencies are visible) is the strongest model that stays available; ids from independent counters ignore causality, Lamport timestamps do not.
- XA distributed transactions buy exactly-once processing at the price of locks held in doubt, orphaned transactions and a stateful coordinator. Coordination services (ZooKeeper, etcd) offer linearizable operations, a total order (fencing tokens), sessions with ephemeral nodes, and watches, which give leader election, discovery and partition assignment.
- Two-phase commit is atomic but blocking: participants that voted yes cannot decide without the coordinator.
- Raft: terms, one vote per term, up-to-date-log vote rule, majority commit. The simulator verified all five safety properties (election safety, leader append-only, leader completeness, log matching and state machine safety) under random crashes and partitions, and showed them break when the vote rule is removed.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- <a id="references"></a>Kleppmann, M. (2017). *Designing Data-Intensive Applications*, chapters 8 and 9. O'Reilly.
- Lamport, L. (1978). Time, clocks, and the ordering of events in a distributed system. *Communications of the ACM* 21(7), 558-565.
- Herlihy, M. P. and Wing, J. M. (1990). Linearizability: a correctness condition for concurrent objects. *ACM Transactions on Programming Languages and Systems* 12(3), 463-492.
- Gilbert, S. and Lynch, N. (2002). Brewer's conjecture and the feasibility of consistent, available, partition-tolerant web services. *ACM SIGACT News* 33(2), 51-59.
- Fischer, M. J., Lynch, N. A. and Paterson, M. S. (1985). Impossibility of distributed consensus with one faulty process. *Journal of the ACM* 32(2), 374-382.
- Gray, J. (1978). Notes on data base operating systems. In *Operating Systems: An Advanced Course*, Lecture Notes in Computer Science 60, Springer, 393-481.
- Gray, J. and Lamport, L. (2006). Consensus on transaction commit. *ACM Transactions on Database Systems* 31(1), 133-160.
- Lamport, L. (1998). The part-time parliament. *ACM Transactions on Computer Systems* 16(2), 133-169.
- Oki, B. M. and Liskov, B. H. (1988). Viewstamped replication: a new primary copy method to support highly-available distributed systems. *Proceedings of the 7th ACM Symposium on Principles of Distributed Computing (PODC)*, 8-17.
- Ongaro, D. and Ousterhout, J. (2014). In search of an understandable consensus algorithm. *USENIX Annual Technical Conference*, 305-319.
- Corbett, J. C. et al. (2012). Spanner: Google's globally distributed database. *OSDI*.
- Attiya, H. and Welch, J. L. (1994). Sequential consistency versus linearizability. *ACM Transactions on Computer Systems* 12(2), 91-122.
- Mahajan, P., Alvisi, L. and Dahlin, M. (2011). Consistency, availability, and convergence. Technical Report UTCS TR-11-22, University of Texas at Austin.
- Hunt, P., Konar, M., Junqueira, F. P. and Reed, B. (2010). ZooKeeper: wait-free coordination for internet-scale systems. *USENIX Annual Technical Conference*.
- Fidge, C. (1988). Timestamps in message-passing systems that preserve the partial ordering. *Proc. 11th Australian Computer Science Conference*, 56-66. Vector clocks were introduced independently by Mattern (1989).
- Gibbons, P. B. and Korach, E. (1997). Testing shared memories. *SIAM Journal on Computing* 26(4), 1208-1244.
- Kingsbury, K. Jepsen analyses and the Knossos checker, https://jepsen.io ; Porcupine linearizability checker, https://github.com/anishathalye/porcupine.
