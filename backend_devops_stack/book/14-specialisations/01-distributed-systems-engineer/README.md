# 14.1 Distributed systems engineer: build and test a replicated store

> Track: **Deep** · Time: ~40 min · Prerequisites: [7.9 Distributed systems failures](../../07-architecture/09-distributed-systems-failures/README.md), [4.5 Replication, partitioning and scaling](../../04-data/05-replication-partitioning-and-scaling/README.md)
>
> You will be able to: build the parts of a replicated key-value store (a crash-safe write-ahead log, snapshots, leader-based or quorum replication, failover with fencing, partitioning), explain how a consensus protocol such as Raft keeps replicas in agreement, state the consistency guarantee a store gives, make a whole pipeline correct end to end with idempotence and reconciliation, and test it with fault injection, history checking and deterministic simulation.

## Why this matters

Distributed systems engineers build the pieces other engineers treat as reliable: databases, queues, coordination services, replicated caches and the control planes of cloud platforms. The day-to-day work is less about writing new algorithms than about choosing the right guarantee, implementing a known protocol carefully, and proving through relentless testing that it survives crashes, partitions and clock problems. The gap between "works on my laptop" and "correct under failure" is where this role lives.

## The essentials

### Guarantees first

Before code, write down what the system promises:

- **Linearizable**: every operation appears to take effect at one instant between its start and end; reads see the latest write. Needed for locks, leader election, uniqueness.
- **Sequential, causal, read-your-writes**: weaker but cheaper and still useful for many user-facing features.
- **Eventual**: replicas converge if writes stop; conflicts are resolved by last-writer-wins, version vectors or CRDTs.
- **Durability**: how many replicas must persist a write before it is acknowledged, and what `fsync` really does on your storage.

### Building blocks of a replicated store

A replicated key-value store is five parts. Each has one classic bug.

**1. A write-ahead log (WAL).** Before a write changes the in-memory state, it is appended to a log file and flushed to stable storage; on restart the store replays the log to rebuild its state. The details decide whether it is crash-safe:

- Each record carries its length and a checksum (CRC32C is common), so recovery can tell a complete record from a **torn write**, the half-written tail left by a crash, and stop there instead of reading garbage.
- `write()` only copies into the operating system's page cache. Durability needs `fsync` (or `fdatasync`) on the file, and when you create or rename files, on the directory too. Treat an `fsync` error as fatal: after a failed `fsync`, Linux may already have dropped the dirty pages, so retrying can report success for data that is gone (the PostgreSQL "fsyncgate" of 2018).
- `fsync` costs from tens of microseconds on enterprise NVMe drives with power-loss protection to several milliseconds on other disks, so stores use **group commit**: they collect the writes that arrive during one flush and acknowledge them all after the next one. Throughput goes up and every acknowledged write is still durable.

**2. Snapshots and compaction.** A log that only grows makes recovery slower every day. Periodically write the state to a snapshot file (to a temporary name, `fsync`, rename, `fsync` the directory), then delete the log records it covers. Storage engines go further: an LSM tree turns the log into sorted files merged in the background, a B-tree updates pages in place behind its own WAL ([4.5](../../04-data/05-replication-partitioning-and-scaling/README.md)).

**3. Replication.** The leader ships its log to followers. **Synchronous** replication acknowledges after enough replicas have the write (no loss on leader failure, higher latency); **asynchronous** acknowledges at once (fast, and the last writes vanish if the leader dies before shipping them). Leaderless stores (Dynamo-style) write to N replicas and read from several; with W replicas acknowledging writes and R answering reads, **R + W > N** makes every read quorum overlap every write quorum, though by itself it does not give linearizability (concurrent writes, sloppy quorums and read repair races still need care).

**4. Failover with fencing.** When the leader stops responding, a new one is elected. The old leader may only be paused (a long garbage collection, a VM migration, a network partition), and when it wakes it still believes it is the leader. Two leaders accepting writes is **split brain**. Detection cannot be made perfect, so make it harmless: every leadership term gets a monotonically increasing number (Raft's term, ZooKeeper's zxid, an etcd lease revision), the leader attaches it to every write as a **fencing token**, and storage rejects any token lower than the highest it has seen.

```mermaid
sequenceDiagram
  autonumber
  participant A as Old leader A (term 7)
  participant E as Election (Raft or etcd)
  participant B as New leader B
  participant S as Storage
  A->>S: write x=1, token 7
  S-->>A: ok (highest token seen: 7)
  Note over A: long GC pause, misses heartbeats
  E->>B: B elected for term 8
  B->>S: write x=2, token 8
  S-->>B: ok (highest token seen: 8)
  Note over A: pause ends, A still thinks it leads
  A->>S: write x=3, token 7
  S--xA: rejected, token 7 < 8
  A->>E: steps down after learning term 8
```

*Fencing makes a stale leader harmless rather than trying to make failure detection perfect, which is impossible in an asynchronous network.*

**5. Partitioning.** When one replica group cannot hold the data or the load, split the key space into partitions (shards), each its own replica group. Hash partitioning spreads load evenly but loses range scans; range partitioning keeps ranges but needs splitting hot ranges. Consistent hashing, or a fixed number of many small partitions assigned to nodes (as Cassandra's virtual nodes and many SQL systems do), lets you add a node by moving a few partitions instead of rehashing everything. A transaction that spans partitions now needs a commit protocol across groups, which is where most of the remaining complexity lives.

### Consensus with Raft

Raft (Ongaro and Ousterhout, 2014) is the most widely implemented consensus algorithm (etcd, Consul, CockroachDB, TiKV and others):

```mermaid
sequenceDiagram
  participant C as Client
  participant L as Leader (term 5)
  participant F1 as Follower 1
  participant F2 as Follower 2
  C->>L: put x = 7
  L->>L: append entry 42 to local log
  par replicate
    L->>F1: AppendEntries term 5, entry 42
    L->>F2: AppendEntries term 5, entry 42
  end
  F1-->>L: success, log persisted
  Note over L: majority of 3 has entry 42, so it is committed
  L->>L: apply to state machine
  L-->>C: ok
  F2--xL: no reply, partitioned
  Note over F1,F2: if the leader dies, a follower with an up-to-date log wins an election for term 6
```

*A write is committed once a majority has persisted it; a minority partition cannot commit, which is how Raft stays safe while losing availability on the minority side.*

Key pieces: terms and randomised election timeouts, log matching, commit on majority, only up-to-date candidates can win, membership changes one server at a time, snapshots to truncate logs, and linearizable reads through the leader with a lease or a read index.

### End-to-end correctness

The **end-to-end argument** (Saltzer, Reed and Clark, 1984) says that a guarantee only the endpoints can check must be implemented at the endpoints; reliability in the layers between helps performance but cannot replace it. TCP retransmits packets, yet a client that times out and retries can still apply a payment twice. Three habits turn a pipeline of individually reliable parts into a correct whole:

- **Idempotence from the edge to storage.** The client generates an idempotency key per logical operation; every hop passes it on; the store records it together with the effect, in the same transaction, and returns the original result for a repeat. Consumers of a queue do the same with message ids, because "exactly once" delivery is at-least-once plus deduplication ([3.5](../../03-backend-services/05-queues-and-background-jobs/README.md)).
- **One source of truth, everything else derived.** Write each fact once, to a log or a primary database, and build caches, search indexes and analytics tables from it by replaying changes ([4.8](../../04-data/08-schema-evolution-and-cdc/README.md)). A derived store that drifts can be rebuilt; two stores written independently by the application can only be argued about.
- **Audits and reconciliation.** Bugs and partial failures happen anyway, so check the invariants continuously in production: every ledger entry has a matching entry, the search index has every live order, totals match between the source and the warehouse. A nightly job that compares and reports, and a runbook for repairing, catch what tests missed.

### Testing like it matters

| Technique | What it finds | Tools |
| --- | --- | --- |
| Property and unit tests | Logic errors in small pieces | Language test frameworks |
| Fault injection with history checking | Lost writes, stale reads, split brain under partitions and crashes | Jepsen, Maelstrom |
| Deterministic simulation testing | Rare interleavings, reproducible with a seed | FoundationDB-style simulators, TigerBeetle's VOPR, Antithesis |
| Model checking | Design bugs before code | TLA+, P |

Jepsen-style tests run real nodes, inject partitions, clock skew and crashes, record every operation's start, end and result, then check the history against the promised consistency model. Checking linearizability is expensive in general (NP-complete), so checkers such as Knossos, Porcupine and Elle prune cleverly, and test histories stay short. Deterministic simulation runs the whole cluster in one process with simulated network, disk and time, so one seed reproduces a failure exactly.

The core of a deterministic simulator is small. Everything nondeterministic (time, message delivery order, drops, disk faults, random numbers) comes from one seeded generator, nodes are plain objects driven by a single loop, and invariants are checked after every step:

```python
import heapq, random

class Sim:
    def __init__(self, seed: int, nodes: dict):
        self.rng, self.now, self.queue, self.nodes = random.Random(seed), 0.0, [], nodes
        self.seq = 0                                       # tie-breaker keeps ordering deterministic

    def send(self, src, dst, msg):
        if self.rng.random() < 0.05:
            return                                         # drop 5% of messages
        delay = self.rng.expovariate(1 / 0.010)            # about 10 ms, random
        self.seq += 1
        heapq.heappush(self.queue, (self.now + delay, self.seq, dst, src, msg))

    def run(self, until: float, check):
        while self.queue and self.now < until:
            self.now, _, dst, src, msg = heapq.heappop(self.queue)
            if self.rng.random() < 0.001:
                self.nodes[dst].crash_and_recover()        # lose unsynced state, replay the WAL
            self.nodes[dst].receive(self, src, msg)
            check(self.nodes)                              # e.g. "at most one leader per term"

for seed in range(10_000):                                 # each seed is a different, replayable world
    Sim(seed, make_cluster(5)).run(until=60.0, check=at_most_one_leader_per_term)
```

When seed 7,312 breaks the invariant, running seed 7,312 again replays the same messages, drops and crashes in the same order, so the bug can be debugged step by step. The price is discipline: the production code must take its clock, network and randomness through interfaces the simulator can replace, which is easiest to design in from the start, as FoundationDB and TigerBeetle did.

## In practice

Fly.io's Gossip Glomers challenges use Jepsen's Maelstrom to test small distributed programs over stdin and stdout. A minimal Go node for the broadcast challenge:

```go
package main

import (
    "encoding/json"
    "sync"
    maelstrom "github.com/jepsen-io/maelstrom/demo/go"
)

func main() {
    n := maelstrom.NewNode()
    var mu sync.Mutex
    seen := map[int]bool{}

    n.Handle("broadcast", func(msg maelstrom.Message) error {
        var body map[string]any
        json.Unmarshal(msg.Body, &body)
        v := int(body["message"].(float64))
        mu.Lock()
        isNew := !seen[v]
        seen[v] = true
        mu.Unlock()
        if isNew { // gossip to peers; a real solution retries until acknowledged
            for _, peer := range n.NodeIDs() {
                if peer != n.ID() { n.Send(peer, map[string]any{"type": "broadcast", "message": v}) }
            }
        }
        if _, ok := body["msg_id"]; ok {
            return n.Reply(msg, map[string]any{"type": "broadcast_ok"})
        }
        return nil
    })
    // handlers for "read" and "topology" omitted
    n.Run()
}
```

Run it with `maelstrom test -w broadcast --bin ./node --node-count 5 --time-limit 20 --nemesis partition`, read the failure, add retries, and repeat. That loop is the job in miniature.

A crash-safe WAL append and recovery in Go, the first piece of the store: length and CRC32C before each record, `fsync` before acknowledging, and a recovery loop that stops cleanly at a torn tail.

```go
var crcTable = crc32.MakeTable(crc32.Castagnoli)

// Append writes one record and returns only when it is on stable storage.
func (w *WAL) Append(rec []byte) error {
    var hdr [8]byte
    binary.LittleEndian.PutUint32(hdr[0:4], uint32(len(rec)))
    binary.LittleEndian.PutUint32(hdr[4:8], crc32.Checksum(rec, crcTable))
    if _, err := w.f.Write(append(hdr[:], rec...)); err != nil {
        return err
    }
    if err := w.f.Sync(); err != nil {   // fsync; on error, stop the process, never retry
        log.Fatalf("wal fsync failed: %v", err)
    }
    return nil
}

// Replay calls apply for every complete record and truncates a torn tail.
func Replay(f *os.File, apply func([]byte) error) error {
    r := bufio.NewReader(f)
    var good int64
    for {
        var hdr [8]byte
        if _, err := io.ReadFull(r, hdr[:]); err != nil {
            break                                     // clean end or torn header
        }
        n := binary.LittleEndian.Uint32(hdr[0:4])
        rec := make([]byte, n)
        if _, err := io.ReadFull(r, rec); err != nil ||
            crc32.Checksum(rec, crcTable) != binary.LittleEndian.Uint32(hdr[4:8]) {
            break                                     // torn or corrupt record: stop here
        }
        if err := apply(rec); err != nil {
            return err
        }
        good += 8 + int64(n)
    }
    return f.Truncate(good)                           // drop the partial tail before new appends
}
```

A real store adds group commit (a goroutine that batches pending appends into one `Sync`), log segments with snapshots, and a guard against a bad length field allocating gigabytes. The test that matters is a crash test: kill the process at random points (or cut power in a VM) thousands of times and check that every acknowledged write survives and no unacknowledged garbage appears.

## Production checklist

- [ ] The consistency and durability guarantees are written down and tested.
- [ ] A proven protocol or library is used rather than an invented one.
- [ ] Fault-injection tests with history checking run in CI or nightly.
- [ ] Critical designs are model checked or simulated deterministically.
- [ ] Membership changes, snapshots and disk-full or slow-disk cases are tested, not only happy paths.
- [ ] The WAL checksums every record, `fsync`s before acknowledging, treats `fsync` failure as fatal, and recovers from a torn tail.
- [ ] Every leader-issued write carries a fencing token that storage checks.
- [ ] Idempotency keys travel from the client to the store; derived stores can be rebuilt from the source; reconciliation jobs check key invariants.

## Common mistakes

- **Trusting wall clocks for ordering.** Use logical clocks, terms or bounded-uncertainty clocks.
- **Inventing a consensus protocol.** Use Raft or Paxos implementations that have been tested for years.
- **Testing only crashes.** Partitions, pauses (garbage collection) and slow disks cause most real bugs.
- **Confusing acknowledgement with durability.** A write in the page cache is not on disk.
- **Retrying a failed `fsync`.** The kernel may have discarded the data; crash and recover from the log instead.
- **Failover without fencing.** A paused old leader wakes up and writes; only a token check at the storage stops it.
- **Relying on the queue for exactly once.** Delivery is at least once; deduplicate at the consumer with an idempotency key.

## Summary

- State the guarantee first; it decides the protocol and the cost.
- Raft commits on majority and sacrifices minority-side availability to stay consistent.
- Test with faults and history checking, deterministic simulation and model checking.
- A store is a checksummed, fsynced WAL, snapshots, replication (synchronous, asynchronous or quorum with R + W > N), fenced failover and partitioning.
- Correctness is end to end: idempotency keys through every hop, derived data rebuilt from one source, and continuous reconciliation.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd edition (O'Reilly, 2026).
- Diego Ongaro and John Ousterhout, [In Search of an Understandable Consensus Algorithm](https://raft.github.io/raft.pdf) (USENIX ATC 2014), and [raft.github.io](https://raft.github.io/).
- [Jepsen analyses](https://jepsen.io/analyses) and the [consistency models map](https://jepsen.io/consistency).
- Roberto Vitillo, *Understanding Distributed Systems*, 2nd edition (2022).
- Alex Petrov, *Database Internals* (O'Reilly, 2019), part I on storage engines and logs, part II on replication and consensus.
- J. H. Saltzer, D. P. Reed and D. D. Clark, "End-to-end arguments in system design", *ACM Transactions on Computer Systems* 2(4), 1984.
- Martin Kleppmann, [How to do distributed locking](https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html) (2016), on fencing tokens.

### Watch

- Kyle Kingsbury, [Jepsen 11: Once more unto the breach](https://www.deconstructconf.com/2019/kyle-kingsbury-jepsen-11-once-more-unto-the-breach) (Deconstruct 2019), and the [Jepsen talks list](https://jepsen.io/talks).

### Reference

- [Gossip Glomers](https://fly.io/dist-sys/) challenges and [Maelstrom](https://github.com/jepsen-io/maelstrom).
- [Learn TLA+](https://learntla.com/).
- [PostgreSQL wiki: Fsync Errors](https://wiki.postgresql.org/wiki/Fsync_Errors), the 2018 fsync investigation.
- [Porcupine](https://github.com/anishathalye/porcupine), a fast linearizability checker in Go.
