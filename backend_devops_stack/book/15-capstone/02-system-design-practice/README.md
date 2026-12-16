# 15.2 System design practice

> Track: **Core** · Time: ~20 min · Prerequisites: [8.1 A method for system design](../../08-system-design/01-a-method-for-system-design/README.md) and Parts 3, 4 and 8
>
> You will be able to: run a system design discussion with a repeatable method, estimate load and storage with back-of-the-envelope numbers, and apply the patterns of this book to a new problem, in a design review or an interview.

## Why this matters

Designing a system is how all the pieces of this book come together, and it is how backend and platform engineers are evaluated: in design reviews at work and in system design interviews. Both reward the same thing: a clear method, explicit requirements, numbers instead of adjectives, and trade-offs stated out loud. Memorising "the Twitter design" does not help when the question changes; a method does.

## The essentials

### A method in six steps

1. **Clarify requirements.** Functional: what the system does (the three to five most important use cases). Non-functional: scale, latency targets, availability, consistency needs, durability, security, cost. Write them down.
2. **Estimate.** Requests per second (average and peak), read/write ratio, data size per item, storage growth per year, bandwidth. Round aggressively.
3. **Define the API and data model.** Main endpoints or events; main entities and their access patterns.
4. **Draw the high-level design.** Clients, edge (CDN, load balancer, gateway), services, data stores, caches, queues. Walk one request through it.
5. **Deep-dive** on the two or three hardest parts: the hot path, the biggest data store, the consistency boundary.
6. **Address bottlenecks and failures.** What breaks first at 10x? What happens when each component fails? How is it deployed, monitored, and recovered?

### Back-of-the-envelope numbers

| Quantity | Rule of thumb |
| --- | --- |
| Seconds per day | about 86,400, round to 10⁵ |
| 1 million requests per day | about 12 per second on average; peaks often 2 to 10x average |
| Main memory reference | about 100 ns |
| Read 1 MB sequentially from memory | about 10 µs or less |
| SSD random read | about 100 µs |
| Round trip within a data centre or zone | about 0.5 ms |
| Round trip across a continent | tens of ms; across an ocean, about 70 to 150 ms |
| One PostgreSQL instance | thousands to tens of thousands of simple queries per second, depending on hardware and query |
| One Redis instance | on the order of 100,000 simple operations per second |

The first rows follow Jeff Dean's well-known "latency numbers every programmer should know" (orders of magnitude; hardware has improved since). The last two are rough, workload-dependent guides, not benchmarks; measure your own.

Worked example: a URL shortener with 100 million new links per month and 100:1 reads to writes. Writes: 10⁸ / (30 × 10⁵) ≈ 40 per second. Reads: about 4,000 per second on average, perhaps 20,000 at peak. Storage: 10⁸ links × 500 bytes ≈ 50 GB per month, 600 GB per year. Conclusion: one relational primary handles the writes easily; reads need a cache (very cacheable) and replicas; storage is modest. The interesting parts are key generation, cache hit ratio, and abuse prevention.

### Patterns to reach for

| Problem | Patterns (chapter) |
| --- | --- |
| Read-heavy, cacheable | CDN and cache-aside, replicas (3.4, 4.5, 8.2) |
| Slow or unreliable side work | Queues, background jobs, 202 Accepted (3.5) |
| Retries and duplicate requests | Idempotency keys, idempotent consumers (3.2, 3.5) |
| Many writes, too big for one node | Partitioning by a high-cardinality key (4.5, 8.2) |
| Cross-service consistency | Outbox, sagas, CDC (7.7) |
| Spiky load or abuse | Rate limiting, load shedding, autoscaling (6.9, 7.8, 12.4) |
| Global users | CDN, regional deployments, geo routing (8.2, 12.5) |
| Search | A derived search index fed from the source of truth (4.7) |

### How to discuss trade-offs

State choices as "X because Y, at the cost of Z": "eventual consistency for the follower count because it is read 1,000 times more than written and a few seconds of staleness is invisible to users, at the cost of occasionally showing an old number". Interviewers and reviewers look for this reasoning more than for any particular technology.

### Practise

```mermaid
flowchart LR
  P[Pick a classic problem]:::note -->|"45 minutes, out loud"| M["Apply the six steps<br/>from 8.1"]:::service
  M -->|"write it up"| D[One-page design]:::data
  D -->|"compare"| Ref[Published solution or a peer review]:::service
  Ref -->|"gaps: failures, operations,<br/>numbers"| L[Notes on what you missed]:::risk
  L -->|"next problem"| P
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Practice works as a loop: timed design, comparison with a good solution, and a written list of what you missed.*

Work through classic problems with the method, out loud and timed (45 minutes): URL shortener, rate limiter, news feed, chat system, notification service, file storage, web crawler, payment system, ride matching. Then compare with published solutions and note what you missed, especially failure handling and operations.

## Production checklist

Use this as the checklist for a design document or design review:

- [ ] Functional and non-functional requirements are explicit, with numbers.
- [ ] Estimates of traffic, storage and bandwidth are shown.
- [ ] API and data model are defined with access patterns.
- [ ] One request is traced end to end through the diagram.
- [ ] Each major choice is written as "X because Y, at the cost of Z".
- [ ] Failure of each component is considered, with the user-visible effect.
- [ ] Deployment, observability, SLOs and cost are covered.

## Common mistakes

- **Jumping to boxes before requirements.** You design the wrong system well.
- **No numbers.** "It needs to scale" without estimates leads to over- or under-engineering.
- **Buzzword architecture.** Kafka, Kubernetes and microservices for 40 writes per second.
- **Ignoring failure and operations.** The design only works when everything is up.
- **Monologue.** In reviews and interviews, check assumptions with the other people as you go.

## Summary

- Method: requirements, estimates, API and data model, high-level design, deep dives, bottlenecks and failures.
- Use round numbers: 10⁵ seconds per day; 1 million per day is about 12 per second.
- Map problems to the patterns of this book; prefer the simplest design that meets the numbers.
- Express trade-offs as "X because Y, at the cost of Z".
- Practise classic problems out loud, timed, then compare and note gaps.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- The ML/AI stack in this repository: [A method for system design](https://github.com/SorinAlexB/BrainZap/blob/main/ml_ai_stack/book/15-system-design/11-system-design-method/README.md) and [System design case studies](https://github.com/SorinAlexB/BrainZap/blob/main/ml_ai_stack/book/15-system-design/13-system-design-case-studies/README.md), with runnable estimates.
- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd ed. (O'Reilly, 2026). The foundation under every design discussion.
- Alex Xu, *System Design Interview: An Insider's Guide*, volume 1 (2020) and, with Sahn Lam, volume 2 (2022). Worked solutions to the classic problems.
- Donne Martin, [The System Design Primer](https://github.com/donnemartin/system-design-primer) on GitHub: free, broad, with Anki cards.
- Mark Richards and Neal Ford, *Fundamentals of Software Architecture*, 2nd ed. (O'Reilly, 2025). Architecture styles and trade-off analysis.

### Watch

- ByteByteGo, [YouTube channel](https://www.youtube.com/@ByteByteGo): short animated system design explainers by Alex Xu's team.
- MIT 6.5840, [Distributed Systems](https://pdos.csail.mit.edu/6.824/): lecture videos and labs (Raft, sharded key-value store) for the theory beneath the designs.

### Reference

- Jeff Dean's latency numbers, as an interactive page by Colin Scott: [Latency Numbers Every Programmer Should Know](https://colin-scott.github.io/personal_website/research/interactive_latency.html).
