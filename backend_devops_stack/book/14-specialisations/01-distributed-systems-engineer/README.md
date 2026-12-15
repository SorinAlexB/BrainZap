# 14.1 Distributed systems engineer: build and test a replicated store

> Track: **Deep** · Time: ~20 min · Prerequisites: [7.9 Distributed systems failures](../../07-architecture/09-distributed-systems-failures/README.md), [4.5 Replication, partitioning and scaling](../../04-data/05-replication-partitioning-and-scaling/README.md)
>
> You will be able to: explain how a consensus protocol such as Raft keeps replicas in agreement, state the consistency guarantee a store gives, and test a distributed system with fault injection, history checking and deterministic simulation.

## Why this matters

Distributed systems engineers build the pieces other engineers treat as reliable: databases, queues, coordination services, replicated caches and the control planes of cloud platforms. The day-to-day work is less about writing new algorithms than about choosing the right guarantee, implementing a known protocol carefully, and proving through relentless testing that it survives crashes, partitions and clock problems. The gap between "works on my laptop" and "correct under failure" is where this role lives.

## The essentials

### Guarantees first

Before code, write down what the system promises:

- **Linearizable**: every operation appears to take effect at one instant between its start and end; reads see the latest write. Needed for locks, leader election, uniqueness.
- **Sequential, causal, read-your-writes**: weaker but cheaper and still useful for many user-facing features.
- **Eventual**: replicas converge if writes stop; conflicts are resolved by last-writer-wins, version vectors or CRDTs.
- **Durability**: how many replicas must persist a write before it is acknowledged, and what `fsync` really does on your storage.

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

### Testing like it matters

| Technique | What it finds | Tools |
| --- | --- | --- |
| Property and unit tests | Logic errors in small pieces | Language test frameworks |
| Fault injection with history checking | Lost writes, stale reads, split brain under partitions and crashes | Jepsen, Maelstrom |
| Deterministic simulation testing | Rare interleavings, reproducible with a seed | FoundationDB-style simulators, TigerBeetle's VOPR, Antithesis |
| Model checking | Design bugs before code | TLA+, P |

Jepsen-style tests run real nodes, inject partitions, clock skew and crashes, record every operation's start, end and result, then check the history against the promised consistency model. Deterministic simulation runs the whole cluster in one process with simulated network, disk and time, so one seed reproduces a failure exactly.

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

## Production checklist

- [ ] The consistency and durability guarantees are written down and tested.
- [ ] A proven protocol or library is used rather than an invented one.
- [ ] Fault-injection tests with history checking run in CI or nightly.
- [ ] Critical designs are model checked or simulated deterministically.
- [ ] Membership changes, snapshots and disk-full or slow-disk cases are tested, not only happy paths.

## Common mistakes

- **Trusting wall clocks for ordering.** Use logical clocks, terms or bounded-uncertainty clocks.
- **Inventing a consensus protocol.** Use Raft or Paxos implementations that have been tested for years.
- **Testing only crashes.** Partitions, pauses (garbage collection) and slow disks cause most real bugs.
- **Confusing acknowledgement with durability.** A write in the page cache is not on disk.

## Summary

- State the guarantee first; it decides the protocol and the cost.
- Raft commits on majority and sacrifices minority-side availability to stay consistent.
- Test with faults and history checking, deterministic simulation and model checking.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd edition (O'Reilly, 2026).
- Diego Ongaro and John Ousterhout, [In Search of an Understandable Consensus Algorithm](https://raft.github.io/raft.pdf) (USENIX ATC 2014), and [raft.github.io](https://raft.github.io/).
- [Jepsen analyses](https://jepsen.io/analyses) and the [consistency models map](https://jepsen.io/consistency).

### Watch

- Kyle Kingsbury, [Jepsen 11: Once more unto the breach](https://www.deconstructconf.com/2019/kyle-kingsbury-jepsen-11-once-more-unto-the-breach) (Deconstruct 2019), and the [Jepsen talks list](https://jepsen.io/talks).

### Reference

- [Gossip Glomers](https://fly.io/dist-sys/) challenges and [Maelstrom](https://github.com/jepsen-io/maelstrom).
- [Learn TLA+](https://learntla.com/).
