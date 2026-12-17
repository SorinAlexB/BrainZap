# 14.9 Solutions and enterprise architecture

> Track: **Deep** · Time: ~40 min · Prerequisites: [7.10 Documenting architecture](../../07-architecture/10-documenting-architecture/README.md), [7.11 Technical leadership and strategy](../../07-architecture/11-technical-leadership-and-strategy/README.md)
>
> You will be able to: describe what solution and enterprise architects do, map business capabilities to applications and technology, manage an application portfolio and technology standards, plan large migrations in waves, compare options with weighted scoring and three-year cost of ownership, integrate enterprise packages without customising them to death, read TOGAF and ArchiMate well enough to work with them, write a technical strategy, and run lightweight architecture governance.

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

### Capability maps in depth

A capability is something the business does, named as a noun ("customer onboarding", "pricing", "invoicing"), independent of who does it or which system supports it. That independence is the point: org charts and systems change every few years, capabilities barely move. A good map has three levels at most (level 1: ten to fifteen domains; level 2: their capabilities; level 3 only where you are investing), and each capability appears once. The Business Architecture Guild's *BIZBOK Guide* is the usual reference for the method.

How to build one in practice:

1. Start from an industry reference map or from the company's products and value streams (the end-to-end stages a customer passes through: discover, buy, onboard, use, renew).
2. Draft level 1 and level 2 with two or three business leads in a workshop, using their words, not system names.
3. Map every application in the portfolio to the capabilities it supports. Capabilities with no application are manual or unmet; capabilities with three applications are duplication.
4. **Heat-map** the result. Colour each capability by strategic importance (from the strategy) and by current maturity (from the owners). Important and immature is where investment goes; unimportant and expensive is where cost can be cut.

```mermaid
quadrantChart
  title Capability heat map: where to invest
  x-axis Low maturity --> High maturity
  y-axis Low strategic importance --> High strategic importance
  quadrant-1 Protect and optimise
  quadrant-2 Invest now
  quadrant-3 Outsource or buy
  quadrant-4 Reduce cost
  EU VAT invoicing: [0.15, 0.85]
  Customer identity: [0.35, 0.78]
  Order management: [0.72, 0.82]
  Analytics: [0.3, 0.55]
  Payroll: [0.65, 0.18]
  Office IT: [0.8, 0.12]
  Document archive: [0.25, 0.22]
```

*Plotting each capability by importance and maturity turns the map into an investment argument: top left gets money, bottom right gets cost cuts.*

### Portfolio rationalisation and retirement

The TIME model needs four facts per application: **business value** (from capability importance and user feedback), **technical fit** (supportability, security posture, vendor support dates, skills), **cost** (licences, infrastructure, support staff and the integrations that only exist to feed it: the three-to-five-year cost of ownership, not the licence line), and **dependencies** (how many interfaces and data flows touch it). Collect them in a repository that is queryable, an EA tool or a version-controlled YAML file like the one below, and refresh them yearly with each owner.

Retiring an application is a project, not a decision. The decommissioning checklist covers: every consumer and interface found (from network flows and API logs, not only documentation) and migrated; data either migrated, archived in a readable format or deleted under the retention policy, including legal holds; users told and trained on the replacement; access, accounts and secrets removed; licences and contracts terminated on their notice dates; infrastructure removed and the cost saving confirmed in the next bill. Skipping the last step is how "retired" systems keep running for years.

### Enterprise packages and integration

Much of an enterprise runs on packages rather than code it wrote: ERP (SAP S/4HANA, Microsoft Dynamics 365, Oracle), CRM (Salesforce, Dynamics), HR, document management, and business-process tools that execute BPMN models. Three rules keep them manageable:

- **Keep the core clean.** Configure the package, do not modify it. Extensions live outside it (side-by-side apps on its extension platform or your own services calling its APIs), so upgrades stay possible. Every modification to the package core is a cost you pay at each upgrade.
- **Integrate through contracts.** The package exposes APIs and events; other systems use those, never its database. Point-to-point links grow quadratically, so most estates use an integration layer: an integration platform (iPaaS) or API gateway for synchronous calls, an event broker for "something happened" ([7.5](../../07-architecture/05-communication-between-services/README.md)), and managed file transfer for the batch partners that remain.
- **Name a master for every data domain.** Customer, product and supplier data exist in several packages. Master data management decides which system is the source of truth for each attribute, how others get updates, and how duplicates are matched and merged.

### Solution design: options, scoring and cost of ownership

A solution architect rarely has one right answer. The useful artefact is an **options analysis**: two to four real options (buy a SaaS, extend the ERP, build a service, do nothing), the criteria agreed with stakeholders **before** scoring, weights that add to 100, and a short rationale per score.

| Criterion (weight) | Buy SaaS | Extend ERP | Build service |
| --- | --- | --- | --- |
| Fit to requirements (30) | 4 | 3 | 5 |
| Time to first country (20) | 5 | 3 | 2 |
| Three-year cost of ownership (20) | 3 | 4 | 2 |
| Integration effort and risk (15) | 3 | 4 | 3 |
| Lock-in and exit cost (15) | 2 | 3 | 5 |
| **Weighted score (out of 5)** | **3.55** | **3.35** | **3.50** |

Scores are 1 to 5; each weighted score is the sum of weight × score divided by 100. The table does not make the decision: it makes the reasoning visible, shows which weights would flip the result (the top two are 0.05 apart, and raising the lock-in weight from 15 to 30 makes building win), and goes into the ADR.

**Total cost of ownership** compares options over the period that matters, usually three to five years:

| Cost over three years (EUR thousand) | Buy SaaS | Build service |
| --- | --- | --- |
| Licences or subscriptions | 270 | 0 |
| Build and integration (one-off) | 120 | 480 |
| Cloud infrastructure | 0 | 90 |
| Run and support staff | 60 | 300 |
| Exit or replacement provision | 50 | 0 |
| **Total** | **500** | **870** |

Building costs more here mainly because people cost more than licences: a team of two to keep a service running for three years is usually the largest line. For cloud-hosted options, price the infrastructure with the provider's calculator at realistic usage, and say which pricing model you assume (on demand, committed-use discounts or savings plans, spot for interruptible work).

Before a design goes live, review it against a **well-architected framework**: AWS's six pillars (operational excellence, security, reliability, performance efficiency, cost optimisation, sustainability), Azure's five (reliability, security, cost optimisation, operational excellence, performance efficiency), or Google Cloud's equivalent. Each is a free checklist of questions; the value is in the gaps it finds, recorded as risks with owners.

### Migrations in waves

A data-centre exit or a large modernisation moves hundreds of applications, so it is run as a programme. Discovery tools and interviews build the inventory and the dependency map; each application gets one of the 7 Rs; applications that talk to each other heavily (shared databases, chatty synchronous calls) are grouped into **move groups** that migrate together, because splitting them puts network latency and egress cost between them; move groups are then scheduled into **waves** of increasing difficulty. Early waves are simple, low-risk applications that teach the team the runbook; the hard, critical systems come once the "migration factory" is practised.

```mermaid
flowchart LR
  inv[("Inventory:<br/>discovery tools,<br/>CMDB, interviews")]:::data
  deps["Dependency map:<br/>network flows,<br/>shared databases"]:::service
  rs["Disposition per app:<br/>retire, retain, rehost,<br/>replatform, refactor ..."]:::note
  groups["Move groups:<br/>apps that must move together"]:::service
  waves["Waves 1..n:<br/>simple first, critical last"]:::infra
  cut["Cutover runbook:<br/>freeze, sync data,<br/>switch DNS, verify"]:::client
  done["Decommission source,<br/>confirm the saving"]:::client
  split["Chatty apps split<br/>across waves"]:::risk
  late["Undiscovered consumer<br/>found at cutover"]:::risk
  inv -->|"apps, servers, owners"| deps
  inv -->|"business value, fit"| rs
  deps -->|"cluster by traffic"| groups
  rs -->|"retire removes apps early"| groups
  groups -->|"schedule by risk"| waves
  waves -->|"each wave"| cut
  cut -->|"success"| done
  cut -.->|"verification fails"| rb["Roll back to source"]:::risk
  split -.->|"latency and egress cost"| waves
  late -.->|"breaks after switch"| cut
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Dependencies decide move groups, risk decides the order of waves, and every cutover has a rollback; the red boxes are the classic surprises.*

Retire and retain come first in the analysis because they shrink the problem: a typical portfolio assessment finds a share of applications nobody uses. The data still decides the schedule: large databases need replication set up days ahead (change data capture or the provider's database migration service) so the cutover window only covers the final sync ([4.8](../../04-data/08-schema-evolution-and-cdc/README.md)).

### Frameworks you will meet

You do not need to adopt a framework, but you will work with people who use them:

- **TOGAF** (The Open Group, 10th edition 2022): its Architecture Development Method is a cycle of phases (Preliminary; A Architecture vision; B Business; C Information systems, meaning data and applications; D Technology; E Opportunities and solutions; F Migration planning; G Implementation governance; H Architecture change management) around a central requirements management process. Read it as a checklist of questions to answer for a large change, not a sequence of documents to produce.
- **ArchiMate**: The Open Group's modelling language with business, application and technology layers and standard relationships (serves, realises, accesses, flows to). It is to enterprise models what UML is to code; C4 ([7.10](../../07-architecture/10-documenting-architecture/README.md)) is the lighter option for software.
- **Zachman Framework**: a six-by-six classification grid (what, how, where, who, when, why against stakeholder perspectives) for organising architecture descriptions, not a method.
- **BABOK** (IIBA): the business analysis body of knowledge, for eliciting and managing requirements. **IAF** (Capgemini's Integrated Architecture Framework) is a similar layered framework used in consulting. **ITIL** describes IT service management (incident, change, problem, service catalogue), which is where architecture meets operations. **RUP** is an older iterative software process from which use cases and architecture-centric iterations survive.

```mermaid
flowchart TB
  pre["Preliminary:<br/>principles, scope, team"]:::note
  a["A. Architecture vision:<br/>stakeholders, goals, sponsor"]:::client
  b["B. Business architecture:<br/>capabilities, processes"]:::service
  c["C. Information systems:<br/>data and applications"]:::service
  d["D. Technology:<br/>platforms, infrastructure"]:::infra
  e["E. Opportunities and solutions:<br/>work packages, build or buy"]:::client
  f["F. Migration planning:<br/>roadmap, transition states"]:::client
  g["G. Implementation governance:<br/>conformance reviews"]:::note
  h["H. Change management:<br/>new needs restart the cycle"]:::note
  req[("Requirements management<br/>(feeds and is fed by every phase)")]:::data
  pre -->|"sets up"| a
  a -->|"approved vision"| b
  b -->|"target business"| c
  c -->|"target apps and data"| d
  d -->|"gap analysis"| e
  e -->|"prioritised packages"| f
  f -->|"roadmap"| g
  g -->|"delivered change"| h
  h -->|"next iteration"| a
  req <-->|"requirements"| b
  req <-->|"requirements"| e
  h -.->|"skipped: architecture<br/>drifts from reality"| drift["Shelfware architecture"]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The TOGAF ADM is a loop around requirements; its value is the questions each phase asks, and it fails when the change-management phase is skipped and models stop matching reality.*

### Writing a technical strategy

Architects are often asked for "a strategy" and deliver a list of goals. Richard Rumelt's structure is more useful: a **diagnosis** (what is actually going on, with evidence: two CRMs cost 400 thousand a year, releases take three weeks, the ERP leaves vendor support in 2027), a **guiding policy** (the approach that deals with it: one customer platform, configure rather than build, retire before migrate), and **coherent actions** (a small number of funded, sequenced steps that follow from the policy, with owners and dates). Write it in a few pages, review it with the executives and the teams who will execute it, and revisit it at least yearly. Ross, Weill and Robertson's *Enterprise Architecture as Strategy* adds the question to settle first: how standardised and how integrated the business processes need to be across units, which decides whether a shared platform or local freedom is right.

### Lightweight governance

Prefer guardrails over gates: published principles and standards, ADRs ([7.10](../../07-architecture/10-documenting-architecture/README.md)), automated fitness functions and policy checks, and an architecture review only for decisions that are expensive to reverse.

The **advice process** described by Andrew Harmel-Law replaces the review board for most decisions: anyone may make an architectural decision, provided they first seek advice from everyone meaningfully affected and from people with relevant expertise, and record the decision and the advice in an ADR. A weekly architecture forum is where advice is offered and decisions are shared, not approved. Architects move from deciding to facilitating, which scales with the number of teams, and the ADR log becomes the governance record. Keep a formal review only for the few decisions that commit large money or are hard to reverse (a new ERP, a second cloud), and measure governance by how fast decisions are made and how often they are revisited, not by how many documents were produced.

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

Compute the weighted scores from the options table above as data, so changing a weight is a one-line edit and the sensitivity is visible:

```python
weights = {"fit": 30, "time": 20, "tco": 20, "integration": 15, "lock_in": 15}
options = {
    "Buy SaaS":      {"fit": 4, "time": 5, "tco": 3, "integration": 3, "lock_in": 2},
    "Extend ERP":    {"fit": 3, "time": 3, "tco": 4, "integration": 4, "lock_in": 3},
    "Build service": {"fit": 5, "time": 2, "tco": 2, "integration": 3, "lock_in": 5},
}

def score(w):
    return {name: sum(w[c] * s[c] for c in w) / sum(w.values()) for name, s in options.items()}

print(score(weights))                                   # Buy SaaS 3.55, Extend ERP 3.35, Build service 3.50
print(score({**weights, "lock_in": 30}))                # lock-in weighs more: Build service 3.70, Buy SaaS 3.35
```

A one-page technical strategy outline that fits the Rumelt structure:

```markdown
# Technical strategy 2027-2028: one customer platform

## Diagnosis
- Two CRMs serve the same capability; together 400k EUR a year and no single customer view.
- Releases of the order system take three weeks; 60% of incidents come from the nightly file sync.
- The ERP version leaves vendor support in June 2027.

## Guiding policy
- One system of record per data domain; integrate through APIs and events, never shared databases.
- Configure packages, keep their core clean; build only where we differentiate (pricing, checkout).
- Retire before we migrate; every migration ends with a confirmed saving.

## Coherent actions (owner, quarter)
1. Choose the target CRM with an options analysis and ADR (head of sales ops, Q1).
2. Replace the nightly sync with order events on the broker (orders team, Q2).
3. Upgrade the ERP in three waves, finance first (ERP lead, Q2-Q4).
4. Decommission the legacy CRM and confirm the saving in the Q1 2028 bill (EA, Q1 2028).
```

## Production checklist

- [ ] A capability map exists and is used in planning conversations.
- [ ] The application portfolio lists owners, costs, health and a disposition for each application.
- [ ] Technology standards and a radar are published and revisited at least yearly.
- [ ] Major solution designs record options, trade-offs, costs and risks as ADRs.
- [ ] Governance is lightweight: automated checks first, reviews only for hard-to-reverse decisions.
- [ ] Capabilities are heat-mapped by strategic importance and maturity, and investment follows the map.
- [ ] Every data domain has a named system of record, and packages are configured, not modified.
- [ ] Options analyses fix criteria and weights before scoring and include three-to-five-year cost of ownership.
- [ ] Migrations are planned in move groups and waves from a dependency map, with a rollback per cutover.
- [ ] Every retirement ends with consumers migrated, data archived or deleted, contracts ended and the saving confirmed.

## Common mistakes

- **Ivory-tower architecture.** Diagrams nobody uses, written far from the teams.
- **Framework worship.** Running every TOGAF phase for a small change.
- **Portfolio without decisions.** A spreadsheet of 400 applications with no dispositions changes nothing.
- **Ignoring data in migrations.** Services move easily; data and its consumers do not.
- **Capability maps named after systems or departments.** "Salesforce" and "Sales team" are not capabilities; the map then changes with every reorganisation and stops being useful.
- **Customising the package core.** Each modification makes the next upgrade a project; extend beside it instead.
- **Scoring options after choosing.** Weights tuned to justify a preferred option are visible to everyone; agree them first.
- **Comparing licence cost with build cost.** Run and support staff are usually the largest line; compare full cost of ownership.
- **"Retired" systems that still run.** Without a decommissioning checklist and a confirmed saving, the old system lives on next to the new one.

## Summary

- Solution architects design across systems for an outcome; enterprise architects shape the whole estate.
- Capability maps, application portfolios, standards and reference architectures are the core tools.
- Plan migrations per application and treat data as the hard part.
- Govern with guardrails and ADRs rather than gates; the advice process lets anyone decide after seeking advice.
- Heat-map capabilities by importance and maturity; rationalise the portfolio with value, fit, full cost and dependencies; retire with a checklist that ends in a confirmed saving.
- Keep package cores clean, integrate through APIs and events, and name a system of record per data domain.
- Compare solution options with criteria and weights fixed in advance and three-to-five-year cost of ownership, and review designs against a well-architected framework.
- Run large migrations as move groups and waves built from a dependency map; write strategy as diagnosis, guiding policy and coherent actions.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Gregor Hohpe, *The Software Architect Elevator* (O'Reilly, 2020).
- The Open Group, [TOGAF Standard](https://www.opengroup.org/togaf) and [ArchiMate](https://www.opengroup.org/archimate-forum/archimate-overview).
- Thoughtworks, [Technology Radar](https://www.thoughtworks.com/radar) and its guide to building your own radar.
- Andrew Harmel-Law, *Facilitating Software Architecture* (O'Reilly, 2024): the advice process and decentralised decision-making.
- Richard Rumelt, *Good Strategy/Bad Strategy* (Crown Business, 2011): diagnosis, guiding policy, coherent actions.
- Jeanne W. Ross, Peter Weill, David C. Robertson, *Enterprise Architecture as Strategy* (Harvard Business School Press, 2006).
- Gregor Hohpe, *Cloud Strategy* (Leanpub, 2020): cloud decisions as enterprise architecture.
- Business Architecture Guild, [*A Guide to the Business Architecture Body of Knowledge (BIZBOK Guide)*](https://www.businessarchitectureguild.org/): capability and value-stream mapping.

### Watch

- [The architect elevator](https://www.thoughtworks.com/en-gb/insights/podcasts/technology-podcasts/architect-elevator) (Thoughtworks Technology Podcast with Gregor Hohpe), and his talks on the [GOTO speaker page](https://gotopia.tech/experts/255/gregor-hohpe).

### Reference

- AWS, [Migration strategies (the 7 Rs)](https://docs.aws.amazon.com/prescriptive-guidance/latest/large-migration-guide/migration-strategies.html).
- AWS Prescriptive Guidance, [Wave planning](https://docs.aws.amazon.com/prescriptive-guidance/latest/application-portfolio-assessment-guide/wave-planning.html) and the [portfolio playbook for large migrations](https://docs.aws.amazon.com/prescriptive-guidance/latest/large-migration-portfolio-playbook/welcome.html).
- The Open Group, [TOGAF Architecture Development Method](https://pubs.opengroup.org/togaf-standard/adm/index.html).
- [AWS Well-Architected Framework](https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html), [Azure Well-Architected Framework](https://learn.microsoft.com/en-us/azure/well-architected/), [Google Cloud Well-Architected Framework](https://cloud.google.com/architecture/framework).
- Andrew Harmel-Law, [Scaling the practice of architecture, conversationally](https://martinfowler.com/articles/scaling-architecture-conversationally.html) (martinfowler.com, 2021).
