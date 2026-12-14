# Part 15: System design and architecture

This part teaches how to design systems that hold up. It is built around Kleppmann's *Designing Data-Intensive Applications* (reliability, data models, storage engines, encoding, replication, partitioning, transactions, consistency, batch and stream processing), and adds a method for system design, software architecture styles, worked case studies, ML system design, ML design patterns and AI agent design patterns. Three further Deep chapters fill in the rest of Kleppmann's book: faults and clocks (15.17), data warehouses and column stores (15.18), and dataflow and end-to-end correctness (15.19). Three more chapters build the ML design patterns that 15.15 only names: problem representation (15.20), training and reproducibility (15.21) and resilient serving (15.22). Nine chapters are Core; thirteen are Deep.

## What you will be able to do

- Reason about availability, tail latency and fan-out with numbers, and describe load with load parameters and percentiles.
- Choose a replication scheme, explain the stale-read guarantees and quorum arithmetic, and handle conflicts.
- Partition data by key range or hash, and explain hot spots and rebalancing.
- Run a system design from requirements and estimates to a diagram, deep dive and bottlenecks, on cases such as a URL shortener, a rate limiter and a news feed.
- Design ML systems and apply ML design patterns (for example Transform) and AI agent design patterns (routing, orchestrator-workers, evaluator-optimizer).

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 15.1 | [Reliable, scalable, maintainable systems](01-reliability-scalability-maintainability/README.md) | Core | ~70 min |
| 15.2 | [Data models and query languages](02-data-models-and-query-languages/README.md) | Deep | ~80 min |
| 15.3 | [Storage engines: B-trees and LSM trees](03-storage-engines/README.md) | Deep | ~80 min |
| 15.4 | [Encoding and schema evolution](04-encoding-and-evolution/README.md) | Deep | ~80 min |
| 15.5 | [Replication](05-replication/README.md) | Core | ~90 min |
| 15.6 | [Partitioning and sharding](06-partitioning/README.md) | Core | ~80 min |
| 15.7 | [Transactions and isolation](07-transactions/README.md) | Deep | ~80 min |
| 15.8 | [Consistency and consensus](08-consistency-and-consensus/README.md) | Deep | ~90 min |
| 15.9 | [Batch processing](09-batch-processing/README.md) | Deep | ~85 min |
| 15.10 | [Stream processing](10-stream-processing/README.md) | Deep | ~90 min |
| 15.11 | [A method for system design](11-system-design-method/README.md) | Core | ~80 min |
| 15.12 | [Software architecture styles](12-architecture-styles/README.md) | Deep | ~90 min |
| 15.13 | [System design case studies](13-system-design-case-studies/README.md) | Core | ~80 min |
| 15.14 | [ML system design](14-ml-system-design/README.md) | Core | ~130 min |
| 15.15 | [ML design patterns](15-ml-design-patterns/README.md) | Core | ~80 min |
| 15.16 | [AI agent design patterns](16-ai-agent-design-patterns/README.md) | Core | ~85 min |
| 15.17 | [Faults, networks and clocks in distributed systems](17-distributed-systems-faults-and-clocks/README.md) | Deep | ~90 min |
| 15.18 | [Data warehouses, star schemas and data cubes](18-analytics-storage-and-data-warehouses/README.md) | Deep | ~75 min |
| 15.19 | [Dataflow systems and end-to-end correctness](19-dataflow-and-correctness/README.md) | Deep | ~100 min |
| 15.20 | [ML design patterns: problem representation](20-ml-design-patterns-problem-representation/README.md) | Core | ~95 min |
| 15.21 | [ML design patterns: training and reproducibility](21-ml-design-patterns-training-and-reproducibility/README.md) | Deep | ~100 min |
| 15.22 | [ML design patterns: resilient serving](22-ml-design-patterns-resilient-serving/README.md) | Deep | ~130 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (15.2, 15.3, 15.4, 15.7, 15.8, 15.9, 15.10, 15.12, 15.17, 15.18, 15.19, 15.21, 15.22); nothing in a Core chapter depends on them.

**Reading order.** The chapters are numbered in the order they were added, which is not always the best reading order. Read 15.17 (faults, networks and clocks) between 15.7 and 15.8: the consensus chapter answers the problems it lists, and 15.8's introduction links back to it. Read 15.18 (data warehouses) any time after 15.3, whose column layouts and run-length encoding it builds on. Read 15.19 (dataflow and end-to-end correctness) after 15.12, because it continues the unbundling argument there and uses 15.10 and 15.17. Read 15.20, 15.21 and 15.22 (the ML design pattern chapters) right after 15.15, in that order: 15.15 introduces the catalogue and builds nine of its patterns, and the three chapters build most of the rest. 15.20 is the only Core chapter of the three.

## Placement check

This part assumes Part 1 (data structures, SQL, how computers work) and Part 3 (probability); 15.9 also uses Part 5 (big data tools), and 15.14 to 15.16 use Parts 6, 13 and 14 (evaluation metrics, the agent loop, model serving and monitoring). If you have designed and operated distributed data systems and are comfortable with replication, partitioning, isolation levels and design interviews, take [placement.yaml](placement.yaml) (14 questions on Part 15 content, no preparation, answers are 0-based indexes) before reading. Six questions are marked (Deep track) and test Deep chapters:

- **11 or more right (of 14):** read 15.14 to 15.16 anyway, because the ML and agent patterns are specific to this book, then take the checkpoint. On the Fast track, count only the 8 questions not marked (Deep track) and pass with 7 or more. The `why` of a missed question names the chapter that covers it.
- **Fewer than 11:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (26 questions, one or more per chapter, covering all twenty-two chapters; the thirteen Deep chapters have one question each, marked (Deep track)) from memory. Whole part: 22 or more right of 26. Fast track (you skipped the Deep chapters): 11 or more right of the 13 questions not marked (Deep track). With a pass, go on to [Part 16: Safety, ethics, and law](../16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md). Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

[Part 16: Safety, ethics, and law](../16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md) asks what these systems should and should not do. The deep chapters (15.2 to 15.4, 15.7 to 15.10, 15.12, 15.17 to 15.19, 15.21, 15.22) follow Kleppmann (the last two follow Lakshmanan, Robinson and Munn) for readers who want the internals.
