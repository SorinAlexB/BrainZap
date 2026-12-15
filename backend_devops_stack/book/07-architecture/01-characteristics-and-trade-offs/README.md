# 7.1 Architecture characteristics and trade-offs

> Track: **Core** · Time: ~20 min · Prerequisites: [0.2 What production-ready means](../../00-start-here/02-what-production-ready-means/README.md), [2.2 Design principles: SOLID, coupling and cohesion](../../02-programming-craft/02-design-principles/README.md)
>
> You will be able to: name the architecture characteristics (quality attributes) that matter for a system, make them measurable with scenarios and fitness functions, run a structured trade-off analysis, and treat cost as a first-class characteristic.

## Why this matters

Architecture is the set of decisions that are expensive to change, and almost every one trades one quality for another: consistency for availability, flexibility for simplicity, speed of delivery for operational cost. Teams that never name the qualities they need end up optimising for the ones that are easy to talk about ("scalable", "microservices") and paying for the ones they forgot (operability, cost, time to change).

## The essentials

### Characteristics, not features

Features say what the system does. Characteristics (also called quality attributes or "-ilities") say how well. The common ones:

| Group | Characteristics |
| --- | --- |
| Operational | Availability, performance (latency, throughput), scalability, elasticity, reliability, recoverability |
| Structural | Maintainability, testability, deployability, modularity, extensibility, portability |
| Cross-cutting | Security, privacy, compliance, observability, usability, accessibility, cost |

You cannot maximise them all, and you should not try. Pick the **three to seven that drive the design**, usually from business goals ("checkout must work on Black Friday" means availability and elasticity) and from implicit expectations (security and observability are always on the list).

### Make them measurable

A word like "scalable" cannot be tested. A **quality attribute scenario** can:

> **Source**: 20,000 users **Stimulus**: open checkout at the start of a sale **Environment**: normal operation **Response**: orders are placed **Measure**: p99 latency under 800 ms and error rate under 0.1% for the first 15 minutes.

Then guard it with a **fitness function**: an automated check that fails when the architecture drifts. Examples: a load test in CI for the scenario above, an import-rule test that forbids the domain layer from importing the web framework, a check that every service has an SLO, a cost budget alert per environment.

### Trade-off analysis

```mermaid
flowchart TD
  G[Business goals and constraints]:::note --> C[Choose 3 to 7 driving characteristics]:::service
  C --> S[Write a measurable scenario for each]:::service
  S --> O[List 2 to 4 candidate designs]:::service
  O --> M{"Score each design against each scenario:<br/>sensitivity points and trade-offs"}:::service
  M --> R[Risks, non-risks, and the decision]:::data
  R --> ADR[Record in an ADR]:::data
  R --> FF[Fitness functions in CI keep it true]:::infra
  FF -.->|"violation: revisit"| M
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The decision comes from comparing candidates against written scenarios, and fitness functions keep checking it after the meeting is over.*

The SEI's Architecture Tradeoff Analysis Method (ATAM) formalises this; a lightweight version fits in an afternoon:

1. Write the scenarios and rank them with stakeholders.
2. For each candidate design, walk each scenario: does it meet it, and what would make it fail?
3. Note **sensitivity points** (a decision that strongly affects one characteristic, like the replication mode for durability) and **trade-off points** (a decision that affects two in opposite directions, like synchronous replication: durability up, latency down).
4. Choose, and write down risks you accept.

"There are no best practices, only trade-offs" is the architect's motto. "It depends" is a fine start to an answer only if the next sentence says on what.

### Cost is a characteristic

Cloud architecture makes cost visible per design choice: cross-zone traffic, per-request serverless pricing versus always-on instances, managed services versus engineers' time. Estimate the monthly cost of each candidate at today's and at 10 times today's load, and include people (on-call, maintenance). A design that is 20% faster and three times the cost is rarely the right answer ([12.6](../../12-operations/06-cost-and-finops/README.md)).

### Architecture quantum

A useful unit from *Fundamentals of Software Architecture*: an **architecture quantum** is an independently deployable part with its own characteristics. If the catalogue must scale to millions of reads and the billing engine must be strongly consistent, they are probably different quanta with different designs, which is a strong hint for service boundaries ([7.3](../03-monolith-first-and-service-boundaries/README.md)).

## In practice

A fitness function as a test: the domain must not depend on frameworks (Python, with import-linter):

```ini
# .importlinter
[importlinter]
root_package = orders

[importlinter:contract:domain-is-pure]
name = Domain does not import web, ORM or vendor SDKs
type = forbidden
source_modules = orders.domain
forbidden_modules =
    fastapi
    sqlalchemy
    stripe
```

Run `lint-imports` in CI. ArchUnit (Java), NetArchTest (.NET) and dependency-cruiser (JavaScript) do the same in other ecosystems.

## Production checklist

- [ ] The system's driving characteristics are written down and ranked, with the business reason for each.
- [ ] Each has a measurable scenario.
- [ ] Major decisions record the trade-offs considered in an ADR.
- [ ] Fitness functions (tests, load tests, budgets, import rules) run automatically.
- [ ] Cost estimates exist for the chosen design at current and 10x load.

## Common mistakes

- **Optimising for every -ility.** The design becomes expensive and complex; choose the few that matter.
- **Adjectives instead of scenarios.** "Highly available" means nothing until it has a number and a condition.
- **Copying a big company's architecture.** Their characteristics and scale are not yours.
- **Forgetting cost and operability.** The cheapest system to run is often the one with fewer moving parts.
- **Decisions without a record.** In a year nobody remembers why, so nobody dares change it.

## Summary

- Characteristics describe how well a system works; pick the three to seven that drive the design.
- Write them as measurable scenarios and guard them with fitness functions.
- Compare candidate designs against the scenarios; note sensitivity and trade-off points.
- Cost and operability are characteristics too.
- Different characteristics in different parts of a system suggest different quanta.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Mark Richards and Neal Ford, *Fundamentals of Software Architecture*, 2nd edition (O'Reilly, 2025).
- Neal Ford, Rebecca Parsons, Patrick Kua and Pramod Sadalage, *Building Evolutionary Architectures*, 2nd edition (O'Reilly, 2022). Fitness functions.
- Len Bass, Paul Clements and Rick Kazman, *Software Architecture in Practice*, 4th edition (Addison-Wesley, 2021). Quality attribute scenarios and ATAM.

### Watch

- Neal Ford and Mark Richards' talks on architecture characteristics and trade-offs from O'Reilly Software Architecture and GOTO conferences, on the GOTO Conferences YouTube channel.

### Reference

- SEI, [Architecture Tradeoff Analysis Method](https://insights.sei.cmu.edu/library/architecture-tradeoff-analysis-method-collection/).
- [ArchUnit](https://www.archunit.org/), [import-linter](https://import-linter.readthedocs.io/), [dependency-cruiser](https://github.com/sverweij/dependency-cruiser).
