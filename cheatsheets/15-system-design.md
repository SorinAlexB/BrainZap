# Cheatsheet: Part 15, System design and architecture

## Formulas (all symbols defined)
- **Availability**: in series multiplies, in parallel 1 − Π(1 − Aᵢ), assuming independence; each extra nine is ten times less downtime. Fan-out to n backends turns per-call slow probability p into 1 − (1 − p)ⁿ.
- **Bloom filter** false-positive probability p ≈ (1 − e^(−kn/m))^k (k hashes, n keys, m bits). B-tree height about log_b(n).
- **Quorums**: w + r > n guarantees overlap; with random sets P(stale) = C(n−w, r)/C(n, r).
- **Partitioning**: `hash mod N` moves N/(N + 1) of the data when a node is added; consistent hashing moves about 1/(N + 1), load spread shrinks as 1/√v for v virtual nodes.
- **Little's law** L = λ·W (70,000 per second at 20 ms = 1,400 in flight). M/M/1: mean response 1/(μ − λ), p99 is 4.6 times that; provision for 50 to 70% utilisation at peak.
- **Hopping windows**: each event is in w/h windows (window w, hop h).
- **Cold-start probability** (simple serverless model) exp(−rate × keep-warm).
- **Rate limiters**: fixed window allows 2L at boundaries; token bucket ≤ C + r·T in any interval of length T. 7 base62 characters give 3.5 × 10¹² codes; hashed ids collide at about √N links.
- **ML system design**: flag when p > c_FP/(c_FP + c_FN) for calibrated p; with mean label delay d, the freshest W days show 1 − (d/W)(1 − e^(−W/d)) of true positives (28% for d = 10, W = 7).
- **Hashed Feature** collision probability 1 − (1 − 1/B)^(n−1) (B buckets, n values). **Voting** over n = 5 samples at p = 0.7 gives 0.837.
- **Agent topology cost**: n (pipeline), n + 2 (supervisor), n · r + 1 (debate) calls.

## Use X when
- Data models: relational for many-to-one, many-to-many and ad hoc queries; document for self-contained one-to-many with locality; graph when anything relates to anything.
- Storage: LSM tree for write-heavy key-value workloads (feature stores, event ingestion); B-tree for read-mostly, range and metadata (registry catalogue); columns for analytics.
- Encoding: add optional fields or fields with defaults; remove only optional fields. Tagged formats (Protocol Buffers, Thrift): never reuse a field number. Avro: the writer's schema must travel with the data.
- Replication: single-leader by default; multi-leader or leaderless only if you can avoid, merge or accept conflicts; version vectors to detect concurrent writes.
- Partitioning: key-range for scans, hash for even load, compound key for both. Local secondary indexes are cheap to write (scatter-gather reads); global indexes read from one place.
- Transactions, in increasing strength: read committed; repeatable read (snapshot reads, InnoDB-style: can lose updates); snapshot isolation (adds first-committer-wins: no lost updates, still write skew); serializable (serial execution, 2PL, SSI). Names differ by product; test your database's real behaviour.
- Consensus (Raft) for linearizable state; avoid two-phase commit where blocking hurts.
- Batch: broadcast hash join for a small side, sort-merge for any size, salt hot keys. Stream: event time for reproducible results; point-in-time joins; idempotent effects for exactly-once.
- System design: requirements (with numbers), estimates, API, data model, high-level design, bottlenecks. Modular monolith as a sound default; sagas instead of distributed transactions; outbox pattern for atomic event publishing.
- Agent patterns: start with workflows (chaining, routing, sectioning, voting); orchestrator-workers or evaluator-optimizer when needed; agents only when the model must choose the path.

## Pitfalls
- Never average percentiles; add histograms.
- Software faults are correlated across machines, so replicas fail together. Human configuration errors are the leading cause of outages.
- Asynchronous replication may lose confirmed writes on failover; replication lag causes stale reads; last write wins loses data.
- Reused field numbers and wrong Avro schemas fail silently.
- Dual writes diverge. A watermark trades latency against dropped late events.
- CAP: with a partition a linearizable register cannot answer every request; safety never depends on timing, liveness does (FLP).
- Training-serving skew inflates offline metrics (0.56 offline, 0.30 deployed in the chapter's fraud simulation). Feedback loops starve the model of data on what it did not show.
- Every service boundary multiplies availabilities, adds latency and removes cross-boundary transactions.
- Rebalancing mostly changes the operating point; the ranking barely changes.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [15.1](../book/15-system-design/01-reliability-scalability-maintainability/README.md) | Reliable, scalable, maintainable systems | Core |
| [15.2](../book/15-system-design/02-data-models-and-query-languages/README.md) | Data models and query languages | Deep |
| [15.3](../book/15-system-design/03-storage-engines/README.md) | Storage engines: B-trees and LSM trees | Deep |
| [15.4](../book/15-system-design/04-encoding-and-evolution/README.md) | Encoding and schema evolution | Deep |
| [15.5](../book/15-system-design/05-replication/README.md) | Replication | Core |
| [15.6](../book/15-system-design/06-partitioning/README.md) | Partitioning and sharding | Core |
| [15.7](../book/15-system-design/07-transactions/README.md) | Transactions and isolation | Deep |
| [15.8](../book/15-system-design/08-consistency-and-consensus/README.md) | Consistency and consensus | Deep |
| [15.9](../book/15-system-design/09-batch-processing/README.md) | Batch processing | Deep |
| [15.10](../book/15-system-design/10-stream-processing/README.md) | Stream processing | Deep |
| [15.11](../book/15-system-design/11-system-design-method/README.md) | A method for system design | Core |
| [15.12](../book/15-system-design/12-architecture-styles/README.md) | Software architecture styles | Deep |
| [15.13](../book/15-system-design/13-system-design-case-studies/README.md) | System design case studies | Core |
| [15.14](../book/15-system-design/14-ml-system-design/README.md) | ML system design | Core |
| [15.15](../book/15-system-design/15-ml-design-patterns/README.md) | ML design patterns | Core |
| [15.16](../book/15-system-design/16-ai-agent-design-patterns/README.md) | AI agent design patterns | Core |

[Part README](../book/15-system-design/README.md). Core = Fast track; Deep = Full track only.

