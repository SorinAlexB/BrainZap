# 7.3 Monolith first, and finding service boundaries

> Track: **Core** · Time: ~20 min · Prerequisites: [4.2 Relational databases in production](../../04-data/02-postgres-in-production/README.md)
>
> You will be able to: weigh the real costs and benefits of microservices, build a modular monolith with enforced boundaries, find service boundaries with bounded contexts, and migrate incrementally with the strangler fig pattern.

## Why this matters

Many teams split a young product into a dozen services and get the worst of both worlds: a "distributed monolith" where every feature needs coordinated changes to five services, every request crosses the network six times, and nobody can run the system on a laptop. Others keep a monolith until hundreds of engineers queue behind one deploy pipeline. The skill is knowing which problem you actually have, and drawing boundaries that hold.

## The essentials

### What microservices buy, and what they cost

| You gain | You pay |
| --- | --- |
| Independent deployment per team | Network calls that fail, time out and add latency |
| Independent scaling of hot components | Distributed data: no cross-service transactions or joins |
| Fault isolation (if designed for it) | Operational load: many pipelines, dashboards, on-call rotations |
| Technology choice per service | Harder testing, debugging and local development |
| Smaller codebases per team | Versioning and compatibility between services |

Microservices are primarily an organisational tool: they let many teams ship independently. Conway's law (Melvin Conway, 1968) says systems mirror the communication structure of the organisations that build them; the "inverse Conway manoeuvre" shapes teams to get the architecture you want.

### Monolith first

Martin Fowler's "MonolithFirst" (2015) argues that almost all successful microservice systems started as monoliths that were split later, because good boundaries are only visible once you understand the domain. Start with a **modular monolith**: one deployable, but internally split into modules with explicit interfaces and no reaching into each other's tables. Enforce the boundaries with tooling (package visibility, architecture tests such as ArchUnit, or a module linter). Shopify's large Rails application is a well-documented example of this approach.

### Signals that it is time to split a component out

- Teams block each other on deploys or code ownership of the same module.
- A component has very different scaling or resource needs (a CPU-heavy image pipeline beside a CRUD API).
- A component needs a different availability or security posture (payments, PCI scope).
- The module boundary is already clean and stable.

### Finding boundaries: bounded contexts

Domain-driven design (DDD, Eric Evans, 2003) gives the main tool. A **bounded context** is a part of the domain within which one model and one language are consistent. "Product" means a catalogue entry with descriptions and images in the catalogue context, a stock-keeping unit with quantities in inventory, and a line with price and tax in billing. Each context owns its model and its data. Good service boundaries usually follow bounded contexts.

Heuristics for a good boundary:

- **High cohesion inside, low coupling outside.** Things that change together live together.
- **Owns its data.** No other service reads its tables; they ask through its API or subscribe to its events.
- **Can do its main job without calling five others synchronously.**
- **Maps to one team.** A service owned by three teams is a smell.

Event storming (a workshop where domain experts and engineers map domain events on a timeline) is a practical way to discover contexts.

### Anti-patterns

- **Distributed monolith**: services that must be deployed together, share a database, or call each other in long synchronous chains.
- **Entity services**: one service per noun (`customer-service`, `order-service`, `product-service`) with only CRUD, so every business process orchestrates many network calls.
- **Shared database**: two services writing the same tables cannot change their schema independently.
- **Nanoservices**: services so small that the network overhead outweighs the logic.

### Migrating: the strangler fig

Do not rewrite. Put a routing layer (proxy or gateway) in front of the monolith, build a new service for one capability, route that capability's traffic to it, and repeat. The monolith shrinks gradually and can be retired when nothing routes to it.

```mermaid
flowchart LR
  C[Clients]:::client -->|"all traffic"| P[Routing layer or gateway]:::infra
  P -->|"/orders/*"| N[New orders service]:::service
  P -->|"everything else"| M[Monolith]:::service
  N -.->|"OrderPlaced events"| M
  N -->|"own data"| ND[(Orders DB)]:::data
  M -->|"shrinking"| MD[(Monolith DB)]:::data
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
```

*The strangler fig pattern moves one capability at a time behind a routing layer, so the monolith shrinks without a big-bang rewrite.*

## Production checklist

- [ ] The reason for each service boundary is written down (team, scaling, isolation, compliance).
- [ ] Each service owns its data; no shared tables between services.
- [ ] Each service is owned by exactly one team.
- [ ] In a monolith, module boundaries are enforced by tooling, not convention.
- [ ] Services can be deployed independently, and are.
- [ ] Migration from a monolith follows the strangler fig, one capability at a time.

## Common mistakes

- **Splitting on day one.** Boundaries drawn before the domain is understood are wrong and expensive to move.
- **Shared databases.** The coupling just moves to the schema.
- **Splitting by technical layer** (a "database service", a "validation service"). Every feature touches all of them.
- **Big-bang rewrites.** They take years and usually fail; strangle incrementally.

## Summary

- Microservices buy independent deployment and scaling at the cost of distributed-systems complexity; they mainly solve organisational problems.
- Start with a modular monolith with enforced boundaries; split when a clear signal appears.
- Draw boundaries along bounded contexts; each service owns its data and belongs to one team.
- Avoid distributed monoliths, entity services and shared databases.
- Migrate with the strangler fig: route one capability at a time to a new service.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Sam Newman, *Building Microservices*, 2nd ed. (O'Reilly, 2021). The standard book; balanced on when not to use them.
- Sam Newman, *Monolith to Microservices* (O'Reilly, 2019). Incremental migration patterns, including the strangler fig.
- Vlad Khononov, *Learning Domain-Driven Design* (O'Reilly, 2021). The most accessible modern introduction to bounded contexts.
- Eric Evans, *Domain-Driven Design* (Addison-Wesley, 2003). The original.
- Matthew Skelton and Manuel Pais, *Team Topologies* (IT Revolution, 2019). Team structures and Conway's law in practice.
- Martin Fowler: [MonolithFirst](https://martinfowler.com/bliki/MonolithFirst.html) (2015), [Microservice Prerequisites](https://martinfowler.com/bliki/MicroservicePrerequisites.html) (2014), [Strangler Fig Application](https://martinfowler.com/bliki/StranglerFigApplication.html); James Lewis and Martin Fowler, [Microservices](https://martinfowler.com/articles/microservices.html) (2014).
- Shopify Engineering, [Deconstructing the Monolith](https://shopify.engineering/deconstructing-monolith-designing-software-maximizes-developer-productivity) (2019).

### Watch

- Josh Evans, [Mastering Chaos: A Netflix Guide to Microservices](https://www.infoq.com/presentations/netflix-chaos-MicroServices/) (QCon San Francisco, 2016). What running hundreds of services really involves.

### Reference

- Chris Richardson, [microservices.io](https://microservices.io/): a catalogue of microservice patterns with trade-offs.
