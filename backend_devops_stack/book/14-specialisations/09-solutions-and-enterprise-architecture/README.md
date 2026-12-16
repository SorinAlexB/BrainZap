# 14.9 Solutions and enterprise architecture

> Track: **Deep** · Time: ~20 min · Prerequisites: [7.10 Documenting architecture](../../07-architecture/10-documenting-architecture/README.md), [7.11 Technical leadership and strategy](../../07-architecture/11-technical-leadership-and-strategy/README.md)
>
> You will be able to: describe what solution and enterprise architects do, map business capabilities to applications and technology, manage an application portfolio and technology standards, plan large migrations, and run lightweight architecture governance.

## Why this matters

Software architects shape one system. Solution architects design how several systems, vendors and teams fit together to deliver a business outcome, often in pre-sales or large programmes. Enterprise architects look across the whole organisation: which capabilities the business needs, which applications provide them, which are duplicated or obsolete, and which technology standards keep the estate manageable. Gregor Hohpe's "architect elevator" image captures the job: riding between the boardroom and the engine room, translating strategy into technical decisions and technical reality back into business terms.

## The essentials

### Layers of an enterprise

```mermaid
flowchart TB
  Strat[Business strategy:<br/>enter EU market, cut cost to serve]:::client -->|"needs"| Cap[Business capabilities:<br/>order management, billing,<br/>customer identity, analytics]:::note
  Cap -->|"realised by"| Apps[Applications and services:<br/>orders SaaS, ERP, CRM,<br/>data warehouse]:::service
  Apps -->|"exchange data through"| Int[Integration: APIs, events,<br/>file transfers, iPaaS]:::infra
  Apps -->|"run on"| Tech[Technology platforms:<br/>cloud landing zone, Kubernetes,<br/>Postgres, identity provider]:::infra
  Apps -->|"store"| Data[(Data domains and owners)]:::data
  Cap -.->|"gap: no capability<br/>for EU VAT invoicing"| Gap[Investment needed]:::risk
  Apps -.->|"two CRMs for one capability"| Dup[Consolidation candidate]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Mapping strategy to capabilities, applications and technology exposes gaps and duplication, which is where enterprise architecture earns its keep.*

### Core tools

- **Capability map**: a stable, hierarchical list of what the business does (not how), used to talk with executives and to locate investments.
- **Application portfolio**: every application with owner, capabilities, cost, technical health and business fit; classify each as tolerate, invest, migrate or eliminate (Gartner's TIME model).
- **Technology radar and standards**: adopt, trial, assess, hold (the Thoughtworks radar format works well internally), with a short list of paved-road choices ([14.2](../02-platform-engineering/README.md)).
- **Reference architectures**: reusable designs for common needs (a web SaaS, an event-driven integration, a data product).
- **Frameworks**: TOGAF's Architecture Development Method and the ArchiMate notation give shared vocabulary in large enterprises; take what helps, avoid ceremony.

### Solution architecture

A solution architect turns a business requirement into a design across systems and vendors: context, requirements and quality attributes ([7.1](../../07-architecture/01-characteristics-and-trade-offs/README.md)), options with trade-offs and costs, integration and data flows, security and compliance, migration and cut-over, and risks. Build-versus-buy analysis, total cost of ownership over three to five years and vendor lock-in are recurring themes.

### Migrations and modernisation

- **Strangler fig**: route traffic gradually from the old system to new services ([7.3](../../07-architecture/03-monolith-first-and-service-boundaries/README.md)).
- **Cloud migration strategies**, often called the "7 Rs": retire, retain, rehost, relocate, replatform, repurchase, refactor; choose per application from the portfolio.
- **Data migration** is usually the hardest part: dual writes or change data capture ([4.8](../../04-data/08-schema-evolution-and-cdc/README.md)), reconciliation and a rollback plan.

### Lightweight governance

Prefer guardrails over gates: published principles and standards, ADRs ([7.10](../../07-architecture/10-documenting-architecture/README.md)), automated fitness functions and policy checks, and an architecture review (or advice process) only for decisions that are expensive to reverse.

## In practice

An application portfolio entry, kept as data so it can be queried and reported:

```yaml
- id: crm-legacy
  name: Legacy CRM
  owner: sales-ops
  capabilities: [customer-management, quotes]
  annual_cost_eur: 180000
  technical_health: 2        # 1 poor to 5 excellent
  business_fit: 3
  disposition: migrate       # tolerate | invest | migrate | eliminate
  target: crm-saas
  risks: [end of vendor support 2027-06, no SSO]
  decision: ADR-0042
```

## Production checklist

- [ ] A capability map exists and is used in planning conversations.
- [ ] The application portfolio lists owners, costs, health and a disposition for each application.
- [ ] Technology standards and a radar are published and revisited at least yearly.
- [ ] Major solution designs record options, trade-offs, costs and risks as ADRs.
- [ ] Governance is lightweight: automated checks first, reviews only for hard-to-reverse decisions.

## Common mistakes

- **Ivory-tower architecture.** Diagrams nobody uses, written far from the teams.
- **Framework worship.** Running every TOGAF phase for a small change.
- **Portfolio without decisions.** A spreadsheet of 400 applications with no dispositions changes nothing.
- **Ignoring data in migrations.** Services move easily; data and its consumers do not.

## Summary

- Solution architects design across systems for an outcome; enterprise architects shape the whole estate.
- Capability maps, application portfolios, standards and reference architectures are the core tools.
- Plan migrations per application and treat data as the hard part.
- Govern with guardrails and ADRs rather than gates.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Gregor Hohpe, *The Software Architect Elevator* (O'Reilly, 2020).
- The Open Group, [TOGAF Standard](https://www.opengroup.org/togaf) and [ArchiMate](https://www.opengroup.org/archimate-forum/archimate-overview).
- Thoughtworks, [Technology Radar](https://www.thoughtworks.com/radar) and its guide to building your own radar.

### Watch

- [The architect elevator](https://www.thoughtworks.com/en-gb/insights/podcasts/technology-podcasts/architect-elevator) (Thoughtworks Technology Podcast with Gregor Hohpe), and his talks on the [GOTO speaker page](https://gotopia.tech/experts/255/gregor-hohpe).

### Reference

- AWS, [Migration strategies (the 7 Rs)](https://docs.aws.amazon.com/prescriptive-guidance/latest/large-migration-guide/migration-strategies.html).
