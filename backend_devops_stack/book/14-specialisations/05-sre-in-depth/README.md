# 14.5 SRE in depth: error budget policy, toil and chaos

> Track: **Deep** · Time: ~35 min · Prerequisites: [12.2 SLOs, error budgets and alerting](../../12-operations/02-slos-and-alerting/README.md), [12.3 Incident response and postmortems](../../12-operations/03-incident-response-and-postmortems/README.md)
>
> You will be able to: design SLOs for APIs, pipelines, storage and jobs and reason about dependency limits, write an error budget policy that leadership signs, run production readiness reviews, measure incidents without misleading averages, prioritise toil by its real cost, run chaos experiments with automatic stop conditions, and run on-call so it is sustainable.

## Why this matters

Site reliability engineers apply software engineering to operations. The Core chapters gave you SLOs, alerts and incident response; this chapter covers the parts that turn those into an operating model: agreements about what happens when reliability slips, a budget for operational work, deliberate experiments that find weaknesses before customers do, and on-call that people can sustain for years. The role spends roughly half its time on engineering projects that remove operational work, and guards that balance.

## The essentials

### The SRE operating loop

```mermaid
flowchart LR
  SLO[SLOs on critical user journeys]:::service -->|"measured every minute"| BUD[(Error budget remaining)]:::data
  BUD -->|"healthy: spend it"| VEL[Ship faster, run chaos experiments, take planned risk]:::service
  BUD -->|"burning or exhausted"| POL[Error budget policy: freeze, reliability work first]:::risk
  VEL -->|"changes cause most outages"| INC[Incidents]:::risk
  POL -->|"prioritises"| ENG[Reliability backlog: fixes, automation, toil removal]:::service
  INC -->|"blameless postmortem, tracked actions"| ENG
  CHAOS[Chaos experiments and game days]:::async -->|"weaknesses found before customers do"| ENG
  PRR[Production readiness review]:::note -->|"new service onboarded with SLOs, runbooks, alerts"| SLO
  ENG -->|"less toil, fewer pages, safer changes"| SLO
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef async fill:#FCE7F3,stroke:#BE185D,color:#831843
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The budget decides between speed and reliability work; incidents, chaos findings and toil all feed one prioritised engineering backlog that makes the next quarter calmer.*

### SLOs beyond request latency

Chapter 12.2 built SLOs for a request-driven API. Other systems need other indicators:

| System | Good SLIs | Example objective |
| --- | --- | --- |
| Request-driven API | Availability (good responses / valid requests), latency below a threshold | 99.9% of checkout requests succeed in under 400 ms over 28 days |
| Data pipeline | Freshness (age of newest processed data), correctness (records passing checks), coverage | 99% of hours, the report table is less than 30 minutes old |
| Storage | Durability (objects readable as written), availability of reads and writes | No more than 1 in 10^9 objects lost per year |
| Scheduled job | Success of each run, completion before a deadline | 99% of nightly billing runs finish by 06:00 |

Write the SLO against a **critical user journey** (search, add to cart, pay), not a component, and set the target from evidence: what users tolerate (support tickets, abandonment as latency rises) and what the system has delivered over the last quarter. An SLO above what you have achieved is a wish; one far below it hides regressions.

**Dependencies cap you.** A request that needs three services in series, each 99.9% available, can be at most about 99.7% available (0.999³). A service cannot promise more than its critical dependencies deliver unless it removes them from the critical path: caches with stale reads, queues that accept work while a dependency is down, fallbacks, or redundancy across independent zones. Draw the dependency graph before agreeing a target, and publish internal SLOs for platform services so their consumers can do the same arithmetic.

**Request-based or time-based.** Counting good requests out of all requests weighs busy hours more, which matches user experience; counting good minutes out of all minutes treats a quiet night like a peak. Request-based is the usual default; time-based suits low-traffic services where a few failed requests would blow the budget.

### Error budget policy

An SLO without consequences is a dashboard. The policy, agreed by product, engineering and SRE leadership in advance, says what happens as the budget is consumed:

```mermaid
stateDiagram-v2
  [*] --> Healthy
  Healthy --> Warning: 50 percent of 28-day budget spent
  Warning --> Healthy: burn rate back to normal
  Warning --> Exhausted: budget fully spent
  Exhausted --> Recovery: freeze risky launches, reliability work prioritised
  Recovery --> Healthy: SLO met over rolling window
  Exhausted --> Escalated: disagreement or repeated exhaustion
  Escalated --> Recovery: leadership decision recorded
  note right of Exhausted
    Only fixes, security patches
    and reliability changes ship
  end note
```

*The policy turns budget states into pre-agreed actions, so the freeze decision is not argued in the middle of an outage.*

Typical clauses: a single incident that consumes more than 20 percent of the budget gets a postmortem with tracked actions; exhausting the budget freezes non-critical launches until the SLO recovers; repeated exhaustion triggers a reliability review; the SLO itself is reviewed quarterly.

### Change, readiness and engagement

Google's SRE workbook reports that roughly 70% of its outages are caused by changes to a live system. That makes the release process the biggest reliability lever an SRE team has: progressive rollouts with automatic analysis ([9.5](../../09-delivery/05-continuous-delivery-and-deployment-strategies/README.md)), feature flags that turn risky code off without a deploy, configuration treated like code, and the ability to roll back faster than you can debug.

A **production readiness review** (PRR) is the gate a service passes before SRE carries its pager, or before it takes production traffic at all: SLOs and dashboards exist; alerts page on symptoms and link runbooks; capacity is planned with headroom (N+2: survive one planned and one unplanned loss); dependencies and their failure modes are listed; backups are tested ([12.5](../../12-operations/05-backups-and-disaster-recovery/README.md)); rollouts are progressive and rollbacks rehearsed; load has been tested to the expected peak and beyond. Teams own the checklist; SRE reviews the evidence.

**Engagement models** decide where SRE sits: embedded in a product team, consulting across many, owning a shared platform that makes reliability the default, or running specific critical services end to end. Most organisations mix them. Whatever the model, SRE can hand the pager back when a service persistently exceeds its error budget or its toil limit; that clause is what keeps "you build it, you run it" honest.

### Measuring incidents honestly

MTTR and MTBF are popular and misleading. Incident durations are heavy-tailed and few in number, so a quarter's mean is dominated by one long outage and swings wildly from noise; Davidovič (2021, in Go deeper) showed with simulations that typical changes in these averages are indistinguishable from chance. Better signals: error budget consumed per incident (impact, not count), the share of incidents detected by alerts before customers, time to mitigate rather than time to "resolve", repeat incidents with the same cause, and the completion rate of postmortem actions.

### Toil

Toil is manual, repetitive, automatable, reactive work that scales with service size and has no lasting value (restarting stuck jobs, hand-approving certificate renewals, copying data for support). Google's SRE practice caps it at about 50 percent of an SRE's time.

- **Measure**: tag tickets and on-call tasks; sample a week of time use.
- **Rank** by frequency times duration times risk.
- **Eliminate** with automation, self-service, product fixes or by stopping the work entirely.

### Toil and interrupts, with numbers

Prioritise automation by what it saves over its life, not by how annoying the task is. A 15-minute task done 40 times a week costs 10 hours a week, about 500 hours a year; automating it in two weeks pays back in under two months. A monthly 30-minute task costs 6 hours a year and probably never pays back, unless its risk (a mistake during a manual certificate rotation takes production down) is the real cost. Count risk, and count the interruption: a task that breaks someone's focus ten times a day costs more than its minutes.

Interrupts deserve their own design: one person per shift takes tickets and small requests so the rest of the team can work on projects, and work that keeps arriving as tickets becomes a self-service tool or a product fix.

### Chaos engineering

Chaos engineering is experimentation: form a hypothesis about steady state, inject a realistic failure, and look for a difference.

1. **Steady state**: a business metric (orders per minute) and SLIs.
2. **Hypothesis**: "If one availability zone's database replica fails, checkout p99 stays under 400 ms and no orders are lost."
3. **Blast radius**: start in staging, then a small share of production traffic, with an abort switch and an owner watching.
4. **Inject**: kill pods, add latency, drop a dependency, fill a disk, expire a certificate (tools: Chaos Mesh, LitmusChaos, AWS Fault Injection Service, Azure Chaos Studio, Gremlin).
5. **Learn**: fix weaknesses, then automate the experiment so it runs regularly.

Game days rehearse people and runbooks as well as systems: a planned failure with the on-call team responding as if it were real.

### Sustainable on-call

- Rotations of at least six to eight people per primary rotation, follow-the-sun where possible.
- At most a couple of incidents per shift on average; more means alerts or reliability need work.
- Compensation or time off, handover notes, a secondary for escalation, and training through shadowing.
- Every page must be actionable; review pages weekly and delete or fix noisy ones ([12.2](../../12-operations/02-slos-and-alerting/README.md)).

## In practice

A Chaos Mesh experiment adding latency to the payments dependency for 10 minutes, scoped to one canary pod:

```yaml
apiVersion: chaos-mesh.org/v1alpha1
kind: NetworkChaos
metadata:
  name: payments-latency
  namespace: team-orders
spec:
  action: delay
  mode: one
  selector:
    labelSelectors: { app: orders-api, track: canary }
  delay:
    latency: "300ms"
    jitter: "50ms"
  direction: to
  target:
    mode: all
    selector:
      labelSelectors: { app: payments-api }
  duration: "10m"
```

Watch the canary's SLIs and the circuit breaker metrics ([7.8](../../07-architecture/08-resilience-patterns/README.md)); if checkout errors rise, the hypothesis failed and the experiment found real work.

An experiment on AWS Fault Injection Service with a **stop condition**: if the checkout SLO alarm fires, the experiment ends itself.

```json
{
  "description": "Stop 30% of orders instances in one AZ for 10 minutes; abort if checkout burns budget fast",
  "targets": {
    "orders-instances": {
      "resourceType": "aws:ec2:instance",
      "resourceTags": { "service": "orders", "chaos": "allowed" },
      "filters": [{ "path": "Placement.AvailabilityZone", "values": ["eu-west-1a"] }],
      "selectionMode": "PERCENT(30)"
    }
  },
  "actions": {
    "stop-instances": {
      "actionId": "aws:ec2:stop-instances",
      "parameters": { "startInstancesAfterDuration": "PT10M" },
      "targets": { "Instances": "orders-instances" }
    }
  },
  "stopConditions": [
    { "source": "aws:cloudwatch:alarm", "value": "arn:aws:cloudwatch:eu-west-1:111122223333:alarm:checkout-fast-burn" }
  ],
  "roleArn": "arn:aws:iam::111122223333:role/fis-orders"
}
```

The stop condition is the burn-rate alert from 12.2, so the experiment spends at most a sliver of error budget, and the `chaos: allowed` tag means only opted-in resources can be touched. Once an experiment passes repeatedly, schedule it (weekly, or in the pipeline after each release) so a regression in resilience is caught the way a failing test is.

## Production checklist

- [ ] An error budget policy is written, signed by product and engineering leadership, and followed.
- [ ] Toil is measured and an engineering backlog removes the biggest items each quarter.
- [ ] Chaos experiments have hypotheses, a limited blast radius and an abort switch, and the useful ones run automatically.
- [ ] Game days rehearse major failure scenarios at least twice a year.
- [ ] On-call load, pages per shift and alert quality are reviewed regularly.
- [ ] SLOs cover critical user journeys, use indicators that fit the system type (freshness for pipelines, durability for storage), and are within what dependencies allow.
- [ ] New services pass a production readiness review before taking traffic or joining an SRE rotation.
- [ ] Incident reporting uses budget consumed, detection source, time to mitigate and action completion, not quarterly MTTR averages alone.
- [ ] Chaos experiments have automatic stop conditions tied to SLO alerts, touch only opted-in resources, and the passing ones run on a schedule.

## Common mistakes

- **SLOs without a policy.** Budgets are exceeded and nothing changes.
- **Chaos without hypotheses.** Breaking things randomly teaches little and loses trust.
- **Starting chaos in production at full scale.** Begin small and build confidence.
- **Heroic on-call.** A few people carrying the pager burn out and leave.
- **An SLO stricter than its dependencies.** Three 99.9% services in series cannot give 99.99%. Do the arithmetic or change the architecture.
- **SLOs on components instead of journeys.** Every service is green and checkout is broken.
- **Managing by MTTR.** Small samples of heavy-tailed durations make the average mostly noise.
- **Automating by annoyance.** Rank toil by hours saved and risk removed over its life.
- **Experiments without a stop condition.** Someone has to notice and stop them by hand, usually too late.

## Summary

- An error budget policy pre-agrees actions as reliability slips.
- Toil is measured, capped and engineered away.
- Chaos engineering tests hypotheses about failure with a controlled blast radius.
- Sustainable on-call needs enough people, actionable pages and regular review.
- SLIs fit the system (availability and latency, freshness and correctness, durability, deadlines); objectives follow critical user journeys and cannot exceed what serial dependencies multiply to.
- Most outages come from change, so progressive rollouts and fast rollback are SRE's biggest lever; production readiness reviews gate new services.
- Measure incidents by budget consumed, detection and mitigation time, and follow-through, not by noisy averages.
- Toil is ranked by lifetime hours and risk; chaos experiments stop themselves when the SLO alarm fires.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Google, [*Site Reliability Engineering*](https://sre.google/sre-book/table-of-contents/) and [*The Site Reliability Workbook*](https://sre.google/workbook/table-of-contents/), including the workbook's example error budget policy.
- Casey Rosenthal and Nora Jones, *Chaos Engineering* (O'Reilly, 2020).
- Alex Hidalgo, *Implementing Service Level Objectives* (O'Reilly, 2020). SLIs for every kind of system, setting targets, and running an SLO culture.
- David N. Blank-Edelman (ed.), *Seeking SRE* (O'Reilly, 2018). How different organisations adopt and adapt SRE.
- Štěpán Davidovič, [*Incident Metrics in SRE*](https://sre.google/resources/practices-and-processes/incident-metrics-in-sre/) (O'Reilly and Google, 2021). Why MTTR misleads, with simulations.

### Watch

- Casey Rosenthal, [Principles of Chaos Engineering](https://www.usenix.org/conference/srecon17americas/program/presentation/rosenthal) (SREcon17 Americas).

### Reference

- Google SRE book chapters [Handling Overload](https://sre.google/sre-book/handling-overload/), [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/) and [The Evolving SRE Engagement Model](https://sre.google/sre-book/evolving-sre-engagement-model/).
- [AWS Fault Injection Service stop conditions](https://docs.aws.amazon.com/fis/latest/userguide/stop-conditions.html).
- [Principles of Chaos Engineering](https://principlesofchaos.org/), [Chaos Mesh](https://chaos-mesh.org/docs/), [LitmusChaos](https://docs.litmuschaos.io/).
