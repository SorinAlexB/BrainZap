# Part 7: Architecture

The decisions that are expensive to change: which qualities matter most, which architecture style fits, where service boundaries go, how services talk and keep their data consistent, how they survive failure, and how architects write decisions down and lead without authority.

Roadmaps this part serves: Software Architect, Backend.

## What you will be able to do

- Name the architecture characteristics that matter for a system and trade them off explicitly.
- Choose between a modular monolith, microservices, event-driven and serverless styles.
- Find service boundaries with domain-driven design.
- Design communication, consistency and resilience between services.
- Record decisions in ADRs and diagrams that people read.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 7.1 | [Architecture characteristics and trade-offs](01-characteristics-and-trade-offs/README.md) | Core | ~15 min |
| 7.2 | [Architecture styles](02-architecture-styles/README.md) | Core | ~15 min |
| 7.3 | [Monolith first, and finding service boundaries](03-monolith-first-and-service-boundaries/README.md) | Core | ~40 min |
| 7.4 | [Domain-driven design](04-domain-driven-design/README.md) | Core | ~15 min |
| 7.5 | [Communication between services](05-communication-between-services/README.md) | Core | ~35 min |
| 7.6 | [API gateways, service discovery and service mesh](06-gateways-discovery-and-service-mesh/README.md) | Deep | ~35 min |
| 7.7 | [Data consistency across services: outbox, sagas, CDC](07-data-consistency-across-services/README.md) | Core | ~40 min |
| 7.8 | [Resilience: timeouts, retries, circuit breakers, load shedding](08-resilience-patterns/README.md) | Core | ~45 min |
| 7.9 | [Distributed systems: failures, clocks and consensus](09-distributed-systems-failures/README.md) | Deep | ~20 min |
| 7.10 | [Documenting architecture: diagrams, ADRs and reviews](10-documenting-architecture/README.md) | Core | ~15 min |
| 7.11 | [Technical leadership and strategy](11-technical-leadership-and-strategy/README.md) | Deep | ~20 min |

On the fast track, read the Core chapters and skip the Deep ones (7.6, 7.9, 7.11) until you need them; no Core chapter depends on a Deep one.
