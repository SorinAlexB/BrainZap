# 15.1 The production readiness review

> Track: **Core** · Time: ~20 min plus the review · Prerequisites: all Core chapters of Parts 2 to 13
>
> You will be able to: run a production readiness review (PRR) of a service, score its gaps by risk, and turn them into a prioritised plan.

## Why this matters

Each chapter gave you a checklist. Real services are judged on all of them at once, and the gaps that hurt most are usually at the seams: an alert that points to a runbook nobody wrote, a canary with no metric to judge it, a backup that the new region cannot reach. A PRR is the structured walk-through that finds those gaps before users do. Google's SRE teams use PRRs before taking on a service, and many companies require one before launch.

## The essentials

### How to run one

```mermaid
flowchart LR
  S["Scope: one service<br/>and its dependencies"]:::note -->|"collect diagrams, SLOs,<br/>dashboards, runbooks"| W[Walk the checklist with the team]:::service
  W -->|"yes, partial, no<br/>+ evidence links"| SC[Score gaps: likelihood x impact]:::service
  SC -->|"high"| B[Launch blockers]:::risk
  SC -->|"medium"| N[Near-term items with owners]:::data
  SC -->|"low, accepted"| A[Accepted risks with review date]:::note
  B -->|"fixed"| L[Launch or continue]:::service
  L -->|"yearly or after big changes"| S
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*A readiness review turns the checklist into evidence and a ranked plan, then repeats as the service changes.*

1. **Scope**: one service and its direct dependencies. Collect its architecture diagram, SLOs, dashboards, runbooks and pipeline.
2. **Walk the checklist below** with the owning team. For each item record: yes, partial or no, plus evidence (a link to the dashboard, the alert rule, the last restore test).
3. **Score each gap** by likelihood and impact. A missing restore test on the orders database is high impact; a missing label on a dev bucket is low.
4. **Plan**: launch blockers (must fix before launch or within days), near-term items (weeks), and accepted risks (written down with an owner and a review date).
5. **Repeat** yearly, and after major changes.

### The consolidated checklist

**Architecture and dependencies** (Parts 3, 4 and 8)
- [ ] Architecture diagram is current; every dependency is listed with its SLO and what happens when it fails.
- [ ] No deep synchronous call chains on user paths; asynchronous work goes through queues with DLQs.
- [ ] Cross-service writes use the outbox; multi-step processes are sagas with compensations.

**API and data** (Parts 3 and 4)
- [ ] API contract in OpenAPI or Protobuf with breaking-change checks in CI.
- [ ] Non-idempotent writes accept idempotency keys; large lists use cursor pagination.
- [ ] Invariants enforced by database constraints; queries indexed; migrations expand-and-contract with lock timeouts.
- [ ] Connection pools sized; caches have TTLs, invalidation and stampede protection.

**Resilience** (Part 8)
- [ ] Timeouts and deadlines on every call; retries with backoff, jitter and budgets at one layer.
- [ ] Circuit breakers and fallbacks for non-critical dependencies; bulkheads per dependency.
- [ ] Rate limiting and load shedding; degraded modes behind kill switches.
- [ ] Failure injection has verified the behaviour.

**Security** (Part 7)
- [ ] Authentication via a standard provider; object-level authorization on every endpoint, tested.
- [ ] OWASP Top 10 controls: parameterised queries, input validation, SSRF protection, security headers.
- [ ] Secrets in a manager or workload identity; secret scanning on push; rotation tested.
- [ ] Dependencies and images scanned; images signed and verified; SBOMs produced.
- [ ] Least-privilege identities for the service, CI and humans.

**Delivery** (Part 11)
- [ ] Trunk-based workflow with protected main and required checks.
- [ ] CI under 10 minutes; one signed artifact per commit, promoted unchanged.
- [ ] Gradual production rollout with automated health analysis; one-step rollback, practised.
- [ ] Feature flags for risky changes; flag inventory with owners.

**Infrastructure** (Part 12)
- [ ] Defined in IaC with remote state, plans reviewed, drift detected.
- [ ] Runs across at least two zones; survives a zone loss at peak.
- [ ] Kubernetes (if used): requests and limits, probes, PDBs, spread, HPA, network policies, GitOps.
- [ ] Load balancer health checks, draining and timeouts aligned with the app.

**Operations** (Part 13)
- [ ] SLOs with burn-rate alerts; every page has a runbook; alert quality reviewed.
- [ ] RED and USE dashboards; traces across all hops including queues; structured logs with trace IDs.
- [ ] Incident process with roles; postmortems with tracked actions; a recent game day.
- [ ] Capacity measured; load test at forecast peak passed; autoscaling limits checked.
- [ ] RPO and RTO defined; PITR; immutable cross-region backups; restore tested recently.
- [ ] Cost per service visible; budgets and anomaly alerts set.

**Ownership**
- [ ] Owning team, on-call rotation and escalation path are documented.
- [ ] A new team member could deploy, roll back and restore using only the docs.

### Scoring gaps

| | Low impact | High impact |
| --- | --- | --- |
| **Likely** | Near-term fix | Launch blocker |
| **Unlikely** | Accept and record | Near-term fix, or blocker if catastrophic (data loss, security) |

Data loss and security gaps are usually blockers regardless of likelihood, because they are irreversible.

## Production checklist

- [ ] A PRR document exists for the service, with evidence links for each item.
- [ ] Gaps are scored and sorted into blockers, near-term work and accepted risks.
- [ ] Blockers have owners and dates; accepted risks have owners and review dates.
- [ ] The next review date is scheduled.

## Common mistakes

- **Ticking boxes without evidence.** "We have alerts" is not the same as "this alert fired in last month's game day".
- **Reviewing only at launch.** Services drift; review again after big changes and at least yearly.
- **Treating every gap as a blocker.** Teams then ignore the process; score by risk.
- **Reviewing without the owning team.** The review becomes an audit instead of shared learning.

## Summary

- A PRR walks a service through every production dimension with evidence.
- Score gaps by likelihood and impact; data loss and security gaps are usually blockers.
- Output: blockers, near-term work and accepted risks, each with an owner.
- Repeat yearly and after major changes.
- The consolidated checklist above is the whole book on one page.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Google SRE book, chapter 32, [The Evolving SRE Engagement Model](https://sre.google/sre-book/evolving-sre-engagement-model/) (production readiness reviews at Google).
- Susan J. Fowler, *Production-Ready Microservices* (O'Reilly, 2016). A full readiness standard with checklists per area.
- AWS, [Operational Readiness Reviews](https://docs.aws.amazon.com/wellarchitected/latest/operational-readiness-reviews/wa-operational-readiness-reviews.html) (Well-Architected guidance).

### Watch

- Google, [The Art of SLOs](https://sre.google/resources/practices-and-processes/art-of-slos/), useful when the review shows your SLOs are missing or weak.

### Reference

- The *Production checklist* sections of every chapter in this book.
