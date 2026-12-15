# 7.2 Architecture styles

> Track: **Core** · Time: ~20 min · Prerequisites: [7.1 Architecture characteristics and trade-offs](../01-characteristics-and-trade-offs/README.md)
>
> You will be able to: recognise the main architecture styles (layered, modular monolith, hexagonal, microkernel, event-driven, microservices, serverless and space-based), say which characteristics each favours, and pick a sensible default for a new product.

## Why this matters

An architecture style is a named, well-understood shape for a system, with known strengths and known costs. Choosing one on purpose saves a team from reinventing it badly, and naming it lets everyone reason about the trade-offs the same way. Choosing one because it is fashionable is how small teams end up running thirty services and a service mesh for a product with a hundred users.

## The essentials

### Two families

- **Monolithic styles** deploy as one unit: layered, modular monolith, hexagonal (ports and adapters), microkernel (plug-in). One build, one deploy, one database, simple transactions.
- **Distributed styles** deploy as many units that talk over the network: service-based, event-driven, microservices, serverless, space-based. Independent deploy and scaling, at the price of network failures, eventual consistency and much more operational work ([7.9](../09-distributed-systems-failures/README.md)).

### The styles at a glance

| Style | Shape | Favours | Costs |
| --- | --- | --- | --- |
| Layered | Presentation, application, domain, data layers | Simplicity, familiarity | Changes cut across all layers; tends to a "big ball of mud" |
| Modular monolith | One deployable split into modules by business capability, with enforced boundaries | Simplicity, fast change, easy to split later | Discipline to keep boundaries |
| Hexagonal (ports and adapters) | Domain in the centre; databases, web and vendors plug in through interfaces | Testability, swappable infrastructure | More interfaces and mapping code |
| Microkernel | Small core plus plug-ins | Extensibility (IDEs, browsers, rules engines) | Plug-in contract design |
| Service-based | A handful (4 to 12) of coarse services, often one shared database | A pragmatic middle ground | Shared database couples deploys |
| Event-driven | Components react to events through a broker | Decoupling, elasticity, responsiveness | Harder to follow a flow; eventual consistency |
| Microservices | Many small services, each owning its data and deploy | Independent teams and scaling, fault isolation | Operational load, distributed data, testing across services |
| Serverless | Functions and managed services, billed per use | Low ops for spiky load, cost at small scale | Cold starts, vendor limits, harder local testing |
| Space-based | Processing units with in-memory replicated data | Extreme elastic scale (ticketing, auctions) | Complexity, data consistency |

### Hexagonal, the style that combines with all the others

```mermaid
flowchart LR
  subgraph In["Driving adapters"]
    HTTP[HTTP controller]:::client
    CLI[CLI or job]:::client
    Consumer[Queue consumer]:::client
  end
  subgraph Core["Application core"]
    UC["Use cases<br/>(input ports)"]:::service
    D[Domain model]:::service
    OP["Output ports:<br/>OrderRepo, Payments, Mailer"]:::service
  end
  subgraph Out["Driven adapters"]
    PG[(PostgreSQL repo)]:::data
    Stripe[Stripe client]:::infra
    SES[Email client]:::infra
    Fake[In-memory fakes for tests]:::note
  end
  HTTP -->|calls| UC
  CLI -->|calls| UC
  Consumer -->|calls| UC
  UC -->|uses| D
  UC -->|depends on interface| OP
  PG -.->|implements| OP
  Stripe -.->|implements| OP
  SES -.->|implements| OP
  Fake -.->|implements in tests| OP
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Dependencies point inward: the core defines the interfaces and the adapters implement them, so the domain can be tested without a database or network.*

Alistair Cockburn's ports and adapters, and its relatives "clean architecture" and "onion architecture", are about the inside of a deployable. You can build a modular monolith whose modules are hexagonal, and later lift one module out as a microservice without rewriting its core.

### Event-driven: two topologies

- **Broker (choreography)**: services publish facts ("OrderPlaced") and others react. Loosely coupled and scalable, but nobody sees the whole flow, and error handling is spread out.
- **Mediator (orchestration)**: a coordinator sends commands step by step and handles failure. Easier to follow and to compensate, at the price of a central component ([7.7](../07-data-consistency-across-services/README.md) covers sagas).

Martin Fowler separates four meanings of "event-driven": event notification, event-carried state transfer, event sourcing and CQRS. Say which one you mean.

### Choosing a style

```mermaid
flowchart TD
  Start[New product or system]:::note --> Q1{"More than about 3 teams<br/>needing independent deploys?"}
  Q1 -->|no| MM["Modular monolith,<br/>hexagonal modules"]:::service
  Q1 -->|yes| Q2{"Do parts have very different<br/>scale or availability needs?"}
  Q2 -->|no| SB["Service-based:<br/>a few coarse services"]:::service
  Q2 -->|yes| MS["Microservices for those parts,<br/>event-driven where async fits"]:::infra
  MM -->|"a module outgrows it"| Extract[Extract that module as a service]:::infra
  Spiky{"Spiky or rare workloads<br/>(webhooks, cron, file processing)?"}:::note -->|yes| SL[Serverless functions beside the main app]:::infra
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*For most new products the default is a modular monolith; distribution is added where team structure or characteristics demand it, not up front.*

Conway's law is a real force: systems tend to mirror the communication structure of the organisation. Pick a style your team shape can sustain ([7.3](../03-monolith-first-and-service-boundaries/README.md)).

## In practice

A modular monolith layout with enforced boundaries (Python; the same idea works in Java packages, .NET projects or TypeScript workspaces):

```text
src/
  billing/            # module: public API in billing/api.py only
    api.py
    domain/
    adapters/
  orders/
    api.py
    domain/
    adapters/
  shared_kernel/      # tiny: ids, money, clock
```

```ini
# .importlinter: modules talk only through each other's api.py
[importlinter:contract:modules]
name = Modules are independent except through their API
type = independence
modules =
    src.billing.domain
    src.orders.domain
```

When a module later needs its own deploy, its `api.py` becomes an HTTP or message contract and the rest moves with it.

## Production checklist

- [ ] The chosen style is named in the architecture docs with the characteristics that drove it.
- [ ] Module or service boundaries are enforced by tooling, not only by convention.
- [ ] The domain core has no framework or vendor imports.
- [ ] Every distributed part has an owner, an SLO and a way to trace requests across it.
- [ ] Event flows are documented, with who publishes and who consumes each event.

## Common mistakes

- **Microservices by default.** You pay the distribution tax before you have the scale or teams that justify it.
- **The distributed monolith.** Services that must deploy together and share a database have the costs of both styles.
- **Layered architecture with no modules.** Every feature touches every layer, and the code turns into one tangle.
- **Choreography for long business processes.** Nobody can tell where an order is stuck. Use orchestration when the flow matters.
- **Serverless for steady heavy load.** Per-request pricing loses to always-on capacity once traffic is high and constant.

## Summary

- Monolithic styles are simple and fast to change; distributed styles buy independent deploy and scaling with operational cost.
- Hexagonal structure keeps the domain testable inside any style.
- Event-driven systems come in broker and mediator topologies; choose by how visible the flow must be.
- Start with a modular monolith and extract services when teams or characteristics demand it.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Mark Richards and Neal Ford, *Fundamentals of Software Architecture*, 2nd edition (O'Reilly, 2025). One chapter per style with ratings.
- Mark Richards, *Software Architecture Patterns*, 2nd edition (O'Reilly, 2022). A short free report.
- Alistair Cockburn, [Hexagonal architecture](https://alistair.cockburn.us/hexagonal-architecture/).
- Martin Fowler, [What do you mean by "Event-Driven"?](https://martinfowler.com/articles/201701-event-driven.html)
- James Lewis and Martin Fowler, [Microservices](https://martinfowler.com/articles/microservices.html).

### Watch

- Martin Fowler's GOTO 2017 keynote "The Many Meanings of Event-Driven Architecture", on the GOTO Conferences YouTube channel.

### Reference

- Microsoft, [Architecture styles](https://learn.microsoft.com/en-us/azure/architecture/guide/architecture-styles/) in the Azure Architecture Center.
