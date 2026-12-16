# 0.2 What production-ready means

> Track: **Core** · Time: ~15 min · Prerequisites: [0.1 How to use this book](../01-how-to-use-this-cookbook/README.md)
>
> You will be able to: name the dimensions of production readiness, compute what an availability target allows, read latency percentiles, and explain why the riskiest moment for a service is a change.

## Why this matters

A service that passes its tests on a laptop can still lose data on its first database failover, fall over when traffic doubles, leak a secret in its logs, or be impossible to debug at 3 a.m. because nobody can tell which request failed. "Production-ready" is the list of things that stop those failures, and almost all of it is invisible in a demo.

## The essentials

### The dimensions

Every later chapter fills in one row of this table.

| Dimension | Question a reviewer asks | Where in the book |
| --- | --- | --- |
| Correctness | Does it do the right thing, including on retries and partial failures? | 3.2, 2.5, 4.6, 7.7 |
| Reliability | What happens when a dependency is slow or down? | 7.8, 12.2 |
| Scalability | What breaks first when load doubles, and how do we add capacity? | 3.4, 8.2, 12.4 |
| Security | Who can call it, what can they do, where are the secrets? | Part 6 |
| Observability | Can we tell what it is doing and why a request failed? | 12.1 |
| Deployability | Can we ship a change in minutes and undo it in seconds? | Part 9 |
| Operability | Is there an owner, a runbook, an on-call rotation and alerts? | 12.2, 12.3 |
| Durability | If we lose a disk, a region or an operator's command, do we lose data? | 12.5 |
| Cost | Do we know what it costs and who pays? | 12.6 |

### Availability, in numbers

Availability is the fraction of time (or of requests) the service works. Each extra nine cuts the allowed downtime by ten.

| Target | Allowed downtime per 30 days |
| --- | --- |
| 99% | 7.2 hours |
| 99.9% | 43.2 minutes |
| 99.95% | 21.6 minutes |
| 99.99% | 4.3 minutes |

At 99.99%, a single slow manual rollback uses the whole month's budget. That is why high targets require automation, not heroics. Dependencies called in series multiply: a request that needs five services, each at 99.9%, succeeds at most 0.999⁵ ≈ 99.5% of the time.

### Latency is a distribution

The mean hides what users feel. Report percentiles: p50 (median), p95, p99. If p99 is 2 s, one request in a hundred takes at least 2 s, and a page that makes 50 backend calls will hit a slow one in about 1 − 0.99⁵⁰ ≈ 40% of loads. This "tail at scale" effect is why backend engineers care about the slowest 1%.

### SLI, SLO, SLA

- **SLI** (service level indicator): a measurement, for example "fraction of HTTP requests answered successfully in under 300 ms".
- **SLO** (objective): the target for the SLI, for example 99.9% over 30 days. The gap to 100% is the **error budget**.
- **SLA** (agreement): a contract with consequences, usually looser than the SLO.

Chapter 12.2 turns these into alerts.

### Change is the main risk

```mermaid
flowchart LR
  C[Code or config change]:::client -->|"small PR"| R[Review and CI checks]:::service
  R -->|"one artifact"| CN[Canary: small share of traffic]:::service
  CN -->|"metrics healthy"| ALL[Full rollout]:::service
  CN -->|"errors or latency up"| RB[Automatic rollback in seconds]:::risk
  ALL -->|"problem found later"| FF[Feature flag off or roll back]:::risk
  RB -->|"blast radius: a few users"| PM[Learn: postmortem]:::note
  FF -->|"blast radius: limited"| PM
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Production readiness is mostly about making each change small, observed and reversible, so a bad one reaches few users for a short time.*

Most outages are triggered by a change: a deploy, a configuration edit, a migration, a certificate expiring, a dependency upgrade. Production readiness is largely about making change safe: small changes, automated tests, gradual rollout, fast rollback, and the ability to see the effect.

### Blast radius

The blast radius of a failure is how much of the system it takes down. Good designs limit it: separate deployments per region, canary releases, per-tenant limits, timeouts so one slow dependency does not exhaust every thread.

## Production checklist

- [ ] The service has a named owning team and an on-call rotation.
- [ ] It has written SLOs for availability and latency.
- [ ] Every dependency is listed, with what happens when it is down.
- [ ] Deploys are automated, gradual, and can be rolled back in minutes.
- [ ] Dashboards and alerts exist and have been tested.
- [ ] Backups exist and a restore has been tested.
- [ ] Secrets are not in code, images or logs.
- [ ] There is a runbook for the top known failure modes.

## Common mistakes

- **Reporting average latency.** It hides the tail. Use percentiles from histograms.
- **Promising 99.99% without the machinery.** Without automated rollout and rollback, that target is fiction.
- **Treating readiness as a launch-day gate only.** Services drift: dependencies change, traffic grows. Re-review regularly.
- **Forgetting serial dependencies.** Five 99.9% dependencies in series cap you near 99.5%.

## Summary

- Production readiness covers correctness, reliability, scalability, security, observability, deployability, operability, durability and cost.
- Each nine of availability divides allowed downtime by ten: 99.9% is about 43 minutes per 30 days.
- Measure latency as percentiles; the tail dominates user experience at scale.
- SLI is a measurement, SLO is a target, the error budget is the gap to 100%.
- Most outages start with a change, so make changes small, gradual and reversible.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Susan J. Fowler, *Production-Ready Microservices* (O'Reilly, 2016). A complete readiness standard; chapter by chapter it matches the dimensions above.
- Betsy Beyer, Chris Jones, Jennifer Petoff and Niall Richard Murphy (eds.), [*Site Reliability Engineering*](https://sre.google/sre-book/table-of-contents/) (O'Reilly, 2016), free online. Start with chapters 3 (Embracing Risk) and 4 (Service Level Objectives).
- Jeffrey Dean and Luiz André Barroso, "The Tail at Scale", *Communications of the ACM* 56(2), 2013, [doi:10.1145/2408776.2408794](https://doi.org/10.1145/2408776.2408794).
- Michael T. Nygard, *Release It! Design and Deploy Production-Ready Software*, 2nd ed. (Pragmatic Bookshelf, 2018).

### Watch

- Google, [The Art of SLOs](https://sre.google/resources/practices-and-processes/art-of-slos/): a free workshop with slides and exercises.

### Reference

- Google, [Production readiness reviews](https://sre.google/sre-book/evolving-sre-engagement-model/), chapter 32 of the SRE book.
