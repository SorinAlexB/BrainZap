# 7.11 Technical leadership and strategy

> Track: **Deep** · Time: ~20 min · Prerequisites: [7.10 Documenting architecture: diagrams, ADRs and reviews](../10-documenting-architecture/README.md)
>
> You will be able to: act as an architect or staff engineer without formal authority, write a technical strategy and vision, align architecture with team structure using Team Topologies, run a technology radar and build-versus-buy decisions, manage technical debt as a portfolio, and communicate decisions to engineers and executives.

## Why this matters

Past a certain size, the hardest problems are not technical. Two teams build the same thing twice, a migration stalls at 70% for a year, a promising platform is adopted by nobody, and leadership hears about risks only after an outage. Architects and staff engineers succeed by shaping decisions across teams: writing things down, building consensus, choosing what not to do, and connecting technical work to business outcomes.

## The essentials

### The roles

- **Staff and principal engineers** lead through technical direction, design reviews, mentoring and unblocking, usually across several teams. Will Larson's archetypes describe the variations: tech lead, architect, solver and right hand.
- **Architects** own the shape of the system and its quality attributes over time, at solution, domain or enterprise level ([14.9](../../14-specialisations/09-solutions-and-enterprise-architecture/README.md)).
- Both spend much of their time on "glue work": documentation, alignment, onboarding and process. It is real engineering work and should be recognised as such.

### Strategy, vision and the documents that carry them

```mermaid
flowchart TB
  Biz["Business goals<br/>e.g. enterprise customers in 2027"]:::note -->|"constrain"| Strat["Technical strategy<br/>diagnosis, guiding policies,<br/>coherent actions"]:::service
  Strat -->|"describes the destination"| Vis["Technical vision<br/>the system in 2 to 3 years"]:::service
  Strat -->|"sets rules for"| ADR["ADRs and design docs<br/>one decision each"]:::data
  Vis -->|"broken into"| Road[Roadmap: migrations and milestones]:::data
  Road -->|"executed by"| Teams[Stream-aligned and platform teams]:::infra
  Teams -->|"learning, metrics,<br/>incidents"| Strat
  Strat -.->|"no diagnosis: a wish list"| Bad[Bad strategy]:::risk
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Strategy connects business goals to everyday decisions; feedback from teams keeps it honest.*

Richard Rumelt's kernel of good strategy fits engineering well: a **diagnosis** (what is actually hard: "every team runs its own deploy scripts; incidents from deploys doubled"), **guiding policies** ("all services deploy through the shared pipeline; exceptions need an ADR"), and **coherent actions** (migrate the top ten services this quarter, staff a platform team). A **vision** document describes the target state in two or three years so that many small decisions point the same way. Keep both short, specific and revisited.

### Team Topologies and Conway's law

Architecture and organisation shape each other. Team Topologies proposes four team types (**stream-aligned**, **platform**, **enabling** and **complicated-subsystem**) and three interaction modes (collaboration, X-as-a-service, facilitating), with the goal of limiting each team's cognitive load. Use the "inverse Conway manoeuvre": design team boundaries to match the architecture you want, for example one team per bounded context ([7.4](../04-domain-driven-design/README.md)).

### Choosing technology

- **Technology radar**: a short, published list of technologies in adopt, trial, assess and hold rings, owned by a small group, updated twice a year. It reduces sprawl without forbidding experiments.
- **Boring technology**: each team gets a few "innovation tokens"; spend them on what differentiates the product, and use well-understood tools for everything else.
- **Build versus buy**: buy (or use managed and open-source) for generic subdomains; build for the core. Compare total cost including people, lock-in and exit cost, not licence price alone.

### Technical debt as a portfolio

Not all debt is bad: some is a deliberate loan. Keep a visible register of significant debt with its interest (incidents, slower delivery, risk), estimate the payoff, and fund it continuously (a share of each team's capacity) plus a few explicit migrations per year. Finish migrations: a half-done migration means two systems to run. Tools for tracking progress across many repositories help, such as codemods and automated pull requests.

### Communicating up and across

Executives need outcomes, risks and options, not architecture diagrams: "Without this migration, enterprise deals need two months of custom work each; with it, two weeks. It costs one team for a quarter." Engineers need context and the reasoning behind decisions. Write first, meet second: a short doc read before a meeting saves hours of discussion. Measure delivery with DORA metrics and developer experience surveys rather than activity counts ([9.5](../../09-delivery/05-continuous-delivery-and-deployment-strategies/README.md)).

## In practice

A one-page technical strategy template:

```markdown
# Strategy: deployment reliability (2027 H1)

## Diagnosis
Deploy-related incidents: 14 of 22 last half. Nine pipelines, three deploy tools,
no standard rollback. Teams spend ~15% of time on pipeline maintenance.

## Guiding policies
1. Every service deploys through the shared pipeline with canary and automatic rollback.
2. Exceptions require an ADR approved by the platform group.
3. Pipeline work is a product: owned by the platform team, with a roadmap and users.

## Coherent actions
- Q1: migrate the 10 highest-traffic services; publish migration guide and codemod.
- Q2: migrate the remaining 25; delete old deploy tooling.
- Measure: change failure rate, time to restore, pipeline maintenance hours.

## Not doing
Replacing the CI system; multi-cloud deploys.
```

## Production checklist

- [ ] A written technical strategy and vision exist, are short, and are reviewed at least yearly.
- [ ] Team boundaries match the intended architecture, and cognitive load is discussed explicitly.
- [ ] A technology radar guides choices; new core technologies need an ADR.
- [ ] Technical debt is tracked as a portfolio with continuous funding; migrations are finished.
- [ ] Major decisions are communicated with outcomes, costs, risks and options.

## Common mistakes

- **Strategy as a list of goals.** Without a diagnosis it guides nothing.
- **Architecture without organisation.** A service split that crosses team boundaries creates constant coordination.
- **Resume-driven technology.** Every new tool is a long-term operational cost.
- **Endless migrations.** Starting is easy; the last 20% needs dedicated effort.
- **Architects as gatekeepers.** Heavy approval processes slow teams and push decisions underground.

## Summary

- Technical leaders influence through writing, reviews, mentoring and alignment.
- Good strategy has a diagnosis, guiding policies and coherent actions; a vision shows the destination.
- Shape teams to match the architecture; manage cognitive load.
- Curate technology with a radar, spend innovation tokens wisely, and decide build versus buy on total cost.
- Treat debt as a funded portfolio and communicate in outcomes.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Tanya Reilly, *The Staff Engineer's Path* (O'Reilly, 2022).
- Will Larson, *Staff Engineer: Leadership Beyond the Management Track* (2021), and [staffeng.com](https://staffeng.com/).
- Matthew Skelton and Manuel Pais, *Team Topologies* (IT Revolution, 2019).
- Richard Rumelt, *Good Strategy Bad Strategy* (Crown Business, 2011).
- Gregor Hohpe, *The Software Architect Elevator* (O'Reilly, 2020).
- Dan McKinley, [Choose boring technology](https://mcfunley.com/choose-boring-technology) (2015).

### Watch

- Tanya Reilly, [Being Glue](https://noidea.dog/glue) (talk and transcript).

### Reference

- [Thoughtworks Technology Radar](https://www.thoughtworks.com/radar) and its guide to building your own radar.
- [Team Topologies key concepts](https://teamtopologies.com/key-concepts).
