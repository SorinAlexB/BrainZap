# 14.5 SRE in depth: error budget policy, toil and chaos

> Track: **Deep** · Time: ~20 min · Prerequisites: [12.2 SLOs, error budgets and alerting](../../12-operations/02-slos-and-alerting/README.md), [12.3 Incident response and postmortems](../../12-operations/03-incident-response-and-postmortems/README.md)
>
> You will be able to: write an error budget policy that leadership signs, measure and cut toil, run chaos experiments safely, and run on-call so it is sustainable.

## Why this matters

Site reliability engineers apply software engineering to operations. The Core chapters gave you SLOs, alerts and incident response; this chapter covers the parts that turn those into an operating model: agreements about what happens when reliability slips, a budget for operational work, deliberate experiments that find weaknesses before customers do, and on-call that people can sustain for years. The role spends roughly half its time on engineering projects that remove operational work, and guards that balance.

## The essentials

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

### Toil

Toil is manual, repetitive, automatable, reactive work that scales with service size and has no lasting value (restarting stuck jobs, hand-approving certificate renewals, copying data for support). Google's SRE practice caps it at about 50 percent of an SRE's time.

- **Measure**: tag tickets and on-call tasks; sample a week of time use.
- **Rank** by frequency times duration times risk.
- **Eliminate** with automation, self-service, product fixes or by stopping the work entirely.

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

## Production checklist

- [ ] An error budget policy is written, signed by product and engineering leadership, and followed.
- [ ] Toil is measured and an engineering backlog removes the biggest items each quarter.
- [ ] Chaos experiments have hypotheses, a limited blast radius and an abort switch, and the useful ones run automatically.
- [ ] Game days rehearse major failure scenarios at least twice a year.
- [ ] On-call load, pages per shift and alert quality are reviewed regularly.

## Common mistakes

- **SLOs without a policy.** Budgets are exceeded and nothing changes.
- **Chaos without hypotheses.** Breaking things randomly teaches little and loses trust.
- **Starting chaos in production at full scale.** Begin small and build confidence.
- **Heroic on-call.** A few people carrying the pager burn out and leave.

## Summary

- An error budget policy pre-agrees actions as reliability slips.
- Toil is measured, capped and engineered away.
- Chaos engineering tests hypotheses about failure with a controlled blast radius.
- Sustainable on-call needs enough people, actionable pages and regular review.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Google, [*Site Reliability Engineering*](https://sre.google/sre-book/table-of-contents/) and [*The Site Reliability Workbook*](https://sre.google/workbook/table-of-contents/), including the workbook's example error budget policy.
- Casey Rosenthal and Nora Jones, *Chaos Engineering* (O'Reilly, 2020).

### Watch

- Casey Rosenthal, [Principles of Chaos Engineering](https://www.usenix.org/conference/srecon17americas/program/presentation/rosenthal) (SREcon17 Americas).

### Reference

- [Principles of Chaos Engineering](https://principlesofchaos.org/), [Chaos Mesh](https://chaos-mesh.org/docs/), [LitmusChaos](https://docs.litmuschaos.io/).
