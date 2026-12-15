# Diagram standard for every BrainZap book

Every new topic added to any stack in this repository gets at least one diagram, and every chapter that explains a flow, an architecture, a lifecycle or a data model shows it as a picture as well as in words. This file is the standard. It applies to people and to AI writers alike.

Diagrams are written in [Mermaid](https://mermaid.js.org/) inside a fenced block (```mermaid). The reader app renders them, GitHub renders them, and they live in the same diff as the prose. Never use ASCII art, screenshots of diagrams, or images fetched from the web.

## Pick the right kind

| You are showing | Mermaid type | Example |
| --- | --- | --- |
| Components and who calls whom | `flowchart LR` (left to right) | client, load balancer, service, cache, database |
| A request or protocol step by step | `sequenceDiagram` | TLS handshake, OAuth code flow, saga |
| States an object moves through | `stateDiagram-v2` | circuit breaker, order lifecycle, subscription |
| Tables and relationships | `erDiagram` | tenants, users, orders |
| A decision | `flowchart TD` with diamond nodes | "which datastore?" |
| Stages over time | `gantt` or `timeline` | a rollout, an incident timeline |
| A hierarchy or map of ideas | `mindmap` | the topics of a part |
| Classes and interfaces | `classDiagram` | a design pattern's participants |

## Make it descriptive

1. **Give it a title** with a front-matter `title:` line, or a sentence just above it that says what to look at.
2. **Label every arrow** with what flows over it: `-->|"HTTPS, JSON"|`, `-->|"miss"|`, `-->|"OrderPlaced event"|`. An unlabelled arrow is a question the reader has to guess.
3. **Show boundaries** with `subgraph`: the browser, the VPC, a Kubernetes namespace, an availability zone, a team's service.
4. **Show failure paths** in the same picture as the happy path, styled with the `risk` class: the timeout, the retry, the dead-letter queue.
5. **Keep it to about 15 nodes.** Split a bigger picture into an overview and a zoom-in.
6. **Number the steps** in a sequence diagram with `autonumber`, and refer to the numbers in the prose.
7. **Explain it in one or two sentences** right below the diagram: what the reader should notice.

## Make it beautiful: the shared palette

Use these class definitions so every diagram in every book shares one visual language. Copy only the classes you use.

```mermaid
flowchart LR
  user([Browser or client]):::client -->|"HTTPS"| lb[Load balancer]:::infra
  lb -->|"HTTP"| api[Orders API]:::service
  api -->|"get/set"| cache[(Redis cache)]:::data
  api -->|"SQL"| db[(PostgreSQL)]:::data
  api -.->|"timeout after 2 s"| pay[Payments API]:::risk
  api -->|"OrderPlaced"| q[[Queue]]:::async

  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef async fill:#FCE7F3,stroke:#BE185D,color:#831843
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

| Class | Use it for | Shape |
| --- | --- | --- |
| `client` | Browsers, mobile apps, users, external callers | `([stadium])` |
| `service` | Your services and functions | `[rectangle]` |
| `data` | Databases, caches, object stores, search indexes | `[(cylinder)]` |
| `infra` | Load balancers, gateways, CDNs, DNS, Kubernetes objects | `[rectangle]` |
| `async` | Queues, topics, event logs, schedulers | `[[subroutine]]` |
| `risk` | Failure paths, attackers, the thing that goes wrong | any; use a dashed arrow `-.->` |
| `note` | Side remarks and legends | `[rectangle]` |

Sequence diagrams and state diagrams do not take classes. Keep them readable instead: short participant aliases (`participant API as Orders API`), `autonumber`, `Note over` for the key insight, and `alt`/`opt` blocks for failure branches.

## Before you finish

- The diagram renders: preview it on GitHub or in the reader (`npm run dev` in `server/`).
- Every label uses words from the chapter, not new jargon.
- Quote labels that contain punctuation: `A -->|"POST /orders"| B`, `B["Orders API (v2)"]`.
- A reader who looks only at the diagram and its one-line explanation understands the idea.
