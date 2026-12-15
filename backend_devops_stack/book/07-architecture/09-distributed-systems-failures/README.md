# 7.9 Distributed systems: failures, clocks and consensus

> Track: **Deep** · Time: ~20 min · Prerequisites: [7.8 Resilience patterns](../08-resilience-patterns/README.md), [4.6 Transactions and consistency](../../04-data/06-transactions-and-consistency/README.md)
>
> You will be able to: name the failure modes of networks, processes and clocks, explain why you cannot tell a slow node from a dead one, use leases and fencing tokens safely, describe what consensus (Raft) gives you and when to rely on a system that provides it, and reason about CAP and PACELC trade-offs in real products.

## Why this matters

As soon as a system has two machines, partial failure is normal: one call succeeds, another times out, and you do not know whether the timed-out one happened. Clocks disagree, processes pause for seconds, networks split. Most production bugs in distributed systems come from assuming otherwise: two leaders both writing, a lock that expired while its holder was paused, events ordered by wall-clock timestamps. You rarely implement consensus yourself, but you constantly choose and configure systems that do, and you must know what they actually promise.

## The essentials

### What can go wrong

The classic "fallacies of distributed computing": the network is reliable, latency is zero, bandwidth is infinite, the network is secure, topology does not change, there is one administrator, transport cost is zero, the network is homogeneous. Each is false in production.

- **Network**: messages are lost, delayed, duplicated and reordered; partitions split nodes into groups that cannot talk.
- **Processes**: crash and restart, or pause (garbage collection, VM migration, CPU starvation) and then carry on as if no time passed.
- **Clocks**: wall clocks drift and jump (NTP corrections, leap seconds); two machines disagree by milliseconds or more. Monotonic clocks only measure durations on one machine.
- **Timeouts cannot distinguish** a dead node, a slow node and a lost reply. A timeout means "unknown", so retried operations must be idempotent ([7.8](../08-resilience-patterns/README.md)).

### Leases and fencing tokens

A lock or leader lease held by a node that pauses can expire while the node still believes it holds it. When it wakes, it writes, and so does the new holder.

```mermaid
sequenceDiagram
  autonumber
  participant A as Worker A
  participant L as Lock service (etcd, ZooKeeper)
  participant B as Worker B
  participant S as Storage
  A->>L: Acquire lease
  L-->>A: Granted, fencing token 33
  Note over A: Long GC pause, lease expires
  B->>L: Acquire lease
  L-->>B: Granted, fencing token 34
  B->>S: Write with token 34
  S-->>B: OK, highest token is now 34
  A->>S: Write with token 33 after waking up
  S-->>A: Rejected, token 33 is older than 34
```

*A lease alone is not safe under pauses; the storage must check a monotonically increasing fencing token and reject writes from stale holders.*

Use locks only from systems built on consensus (etcd, ZooKeeper, Consul, or a database row with a version column), and make the protected resource check the token. A Redis lock with a TTL is fine for efficiency (avoiding duplicate work), not for correctness.

### Ordering without trusting clocks

- **Single-leader ordering**: let one node (a database primary, a Kafka partition leader) assign order.
- **Logical clocks**: Lamport timestamps give a consistent order; vector clocks detect concurrent updates.
- **Hybrid logical clocks** combine wall time and a logical counter (used by CockroachDB and others).
- **Bounded clock uncertainty**: Google Spanner's TrueTime waits out the uncertainty interval to give external consistency, using GPS and atomic clocks.

Never use wall-clock timestamps from different machines for "last write wins" on data that matters; concurrent writes will silently lose one.

### Consensus

Consensus lets a group of nodes agree on a value or an ordered log despite crashes, as long as a **majority** (quorum) is up and can talk. Raft (and Paxos, Zab) elect a leader per term, replicate a log, and commit entries once a majority has stored them. Consequences you should know:

- A 3-node cluster tolerates 1 failure, 5 nodes tolerate 2. An even number adds cost without tolerance.
- Writes need a majority round trip, so spreading nodes across distant regions adds latency to every write.
- Consensus systems are the foundation of etcd (Kubernetes), ZooKeeper (older Kafka), Consul, CockroachDB, Spanner, and Kafka's KRaft mode. Use them; do not write your own.

### CAP and PACELC, honestly

CAP says that during a network **partition** a system must choose between **consistency** (linearizable reads and writes) and **availability** (every non-failed node answers). PACELC adds: **else**, when there is no partition, choose between **latency** and consistency. Real systems are configurable per operation: a database can offer strongly consistent reads from the leader and fast, possibly stale reads from followers. Ask per use case which anomaly is acceptable ([4.6](../../04-data/06-transactions-and-consistency/README.md)).

### Testing for failure

Unit tests do not find these bugs. Use fault injection (kill, pause and partition nodes in staging, [14.5](../../14-specialisations/05-sre-in-depth/README.md)), deterministic simulation testing where frameworks allow it, and read Jepsen analyses of the databases you depend on: they regularly find that systems do not deliver the guarantees their documentation claims.

## In practice

Leader election with a fencing check using a database row (works with any SQL database that has transactions):

```sql
-- one row per job; whoever holds a non-expired lease is leader
UPDATE leases
SET holder = :me, token = token + 1, expires_at = now() + interval '15 seconds'
WHERE name = 'billing-run' AND (expires_at < now() OR holder = :me)
RETURNING token;                    -- no row returned: someone else leads

-- every protected write carries the token and is rejected if stale
UPDATE billing_runs SET status = 'done', fence = :token
WHERE id = :run_id AND fence < :token;
```

Renew the lease well before expiry, and stop work as soon as a renewal fails.

## Production checklist

- [ ] Every remote call has a timeout and every retried operation is idempotent.
- [ ] Locks and leader leases come from a consensus-backed store, and protected resources check fencing tokens.
- [ ] No correctness decision depends on comparing wall clocks across machines.
- [ ] Consensus clusters have an odd number of members (3 or 5) placed in separate failure domains.
- [ ] The consistency level of each read path is a conscious choice, documented.
- [ ] Fault injection (crash, pause, partition, clock skew) runs regularly in a test environment.

## Common mistakes

- **Treating a timeout as a failure.** The operation may have succeeded; retrying a non-idempotent call double-charges.
- **Redis TTL locks for correctness.** A paused holder and a new holder both write.
- **Last write wins by wall clock.** Clock skew silently drops updates.
- **Two-node or four-node quorums.** They tolerate no more failures than one or three nodes.
- **Believing vendor guarantees without evidence.** Check Jepsen reports and test your own failure modes.

## Summary

- Networks, processes and clocks all fail partially; a timeout means unknown, not failed.
- Leases need fencing tokens checked by the resource they protect.
- Order with leaders or logical clocks, not wall clocks.
- Consensus needs a majority; use etcd, ZooKeeper, Consul or a consensus database instead of rolling your own.
- CAP and PACELC are per-operation choices; test failure modes deliberately.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd edition (O'Reilly, 2026). The chapters on the trouble with distributed systems and on consistency and consensus.
- Diego Ongaro and John Ousterhout, [In Search of an Understandable Consensus Algorithm](https://raft.github.io/raft.pdf) (Raft, USENIX ATC 2014), and the [Raft site](https://raft.github.io/) with its visualisation.
- Martin Kleppmann, [How to do distributed locking](https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html) (2016).
- The ML/AI book in this repository: [Distributed systems faults and clocks](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design/17-distributed-systems-faults-and-clocks) and [Consistency and consensus](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design/08-consistency-and-consensus), with runnable simulations.

### Watch

- Martin Kleppmann, Distributed Systems lecture series (University of Cambridge), on YouTube.
- MIT 6.5840, [Distributed Systems](https://pdos.csail.mit.edu/6.824/): lectures and labs, including implementing Raft.

### Reference

- [Jepsen analyses](https://jepsen.io/analyses) of real databases and queues.
- Alex Petrov, *Database Internals* (O'Reilly, 2019). Part II on distributed systems.
