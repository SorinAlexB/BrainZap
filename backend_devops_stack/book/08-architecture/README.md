# Part 4: Distributed systems and microservices

Microservices trade simple problems (one codebase, one database, in-process calls) for hard ones (network failures, partial failure, distributed data, many deployments) in exchange for team autonomy and independent scaling and deployment. This part teaches when the trade is worth it, how to draw boundaries, and the patterns that keep a distributed system standing: timeouts, retries with backoff and jitter, circuit breakers, load shedding, the outbox, sagas and change data capture.

## What you will be able to do

- Decide between a modular monolith and microservices, and find service boundaries with domain-driven design.
- Choose synchronous or asynchronous communication for each interaction.
- Make calls between services resilient: timeouts, retry budgets, circuit breakers, bulkheads, load shedding.
- Keep data consistent across services without distributed transactions.
- Explain what API gateways, service discovery and service meshes do, and when you need them.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 4.1 | [Monolith first, and finding service boundaries](03-monolith-first-and-service-boundaries/README.md) | Core | ~40 min |
| 4.2 | [Communication between services](04-communication-between-services/README.md) | Core | ~35 min |
| 4.3 | [Resilience: timeouts, retries, circuit breakers, load shedding](06-resilience-patterns/README.md) | Core | ~45 min |
| 4.4 | [Data consistency across services: outbox, sagas, CDC](07-data-consistency-across-services/README.md) | Core | ~40 min |
| 4.5 | [API gateways, service discovery and service mesh](08-gateways-discovery-and-service-mesh/README.md) | Deep | ~35 min |

For the theory underneath (replication, partitioning, consensus, clocks), see Part 15 of the [ML/AI stack](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design).
