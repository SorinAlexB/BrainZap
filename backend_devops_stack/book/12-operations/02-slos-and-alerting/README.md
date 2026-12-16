# 12.2 SLOs, error budgets and alerting

> Track: **Core** · Time: ~20 min · Prerequisites: [0.2 What production-ready means](../../00-start-here/02-what-production-ready-means/README.md), [12.1 Observability](../01-observability/README.md)
>
> You will be able to: choose user-centred SLIs, set SLOs, compute error budgets and burn rates, write multiwindow burn-rate alerts, and design an on-call setup that pages only for things that matter.

## Why this matters

Teams that alert on CPU above 80%, every 5xx, and every queue spike get dozens of pages a week, most of which need no action. People stop trusting the pager, and the one alert that matters is missed. SLO-based alerting inverts this: you alert when users are being hurt fast enough to threaten your reliability target, and you get a shared, numeric way to decide between shipping features and fixing reliability.

## The essentials

### Choose SLIs from the user's point of view

An SLI is a ratio of good events to valid events, measured as close to the user as practical (at the load balancer, or with synthetic checks):

| Service type | Typical SLIs |
| --- | --- |
| Request/response API | Availability: share of requests not returning 5xx. Latency: share of requests faster than a threshold (for example 300 ms) |
| Pipeline or batch | Freshness: share of time data is newer than X. Correctness: share of records processed correctly |
| Queue consumer | Share of messages processed within X seconds of being enqueued |

Use "share of requests faster than X" rather than "p99 under X": it composes into an error budget and is easier to alert on.

### Set SLOs

An SLO is a target for an SLI over a window, usually 28 or 30 days rolling: "99.9% of `GET /orders` requests succeed", "99% complete in under 300 ms". Choose targets from what users need and what the system has achieved, not from "as many nines as possible". Each extra nine costs roughly ten times more effort. Different journeys can have different SLOs (checkout stricter than order history).

### Error budgets

```mermaid
flowchart LR
  SLI["SLI: good events / valid events<br/>measured continuously"]:::service -->|"compared with"| SLO["SLO: 99.9% over 30 days"]:::service
  SLO -->|"1 - SLO"| EB["Error budget:<br/>0.1% of requests may fail"]:::data
  EB -->|"burning fast"| Page[Page on-call now]:::risk
  EB -->|"burning slowly"| Ticket[Ticket for the next workday]:::note
  EB -->|"budget spent"| Freeze["Policy: pause risky releases,<br/>invest in reliability"]:::risk
  EB -->|"budget left"| Ship[Ship features, run experiments]:::service
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The error budget turns an SLO into a shared decision rule: spend it on change while it lasts, protect reliability when it runs out.*

The **error budget** is 1 − SLO. At 99.9% over 30 days with 10 million requests, 10,000 requests may fail. An **error budget policy**, agreed with product owners, says what happens as it is consumed: while budget remains, ship freely; when it is exhausted, prioritise reliability work and slow risky launches until it recovers.

### Burn rate

The **burn rate** is how fast you are spending the budget relative to the rate that would use it exactly over the window. Burn rate 1 uses the whole 30-day budget in 30 days; burn rate 14.4 uses 2% of it in one hour (14.4 × 1 h / 720 h = 2%).

### Multiwindow, multi-burn-rate alerts

The Site Reliability Workbook recommends alerting on burn rate over two windows at once: a long window for significance, a short window so the alert resets quickly once the problem is fixed.

| Severity | Burn rate | Long window | Short window | Budget consumed when it fires |
| --- | --- | --- | --- | --- |
| Page | 14.4 | 1 hour | 5 minutes | 2% |
| Page | 6 | 6 hours | 30 minutes | 5% |
| Ticket | 1 | 3 days | 6 hours | 10% |

In Prometheus terms, for a 99.9% SLO (budget 0.001):

```yaml
- alert: OrdersApiErrorBudgetFastBurn
  expr: |
    (
      sum(rate(http_requests_total{service="orders",code=~"5.."}[1h]))
      / sum(rate(http_requests_total{service="orders"}[1h]))
    ) > (14.4 * 0.001)
    and
    (
      sum(rate(http_requests_total{service="orders",code=~"5.."}[5m]))
      / sum(rate(http_requests_total{service="orders"}[5m]))
    ) > (14.4 * 0.001)
  labels: { severity: page }
  annotations:
    summary: "Orders API is burning its 30-day error budget 14x too fast"
    runbook_url: "https://runbooks.example.com/orders/error-budget-burn"
```

Tools such as Sloth and Pyrra generate these rules from a short SLO definition.

### What else deserves an alert

Page only for symptoms that need a human now: SLO burn, and a few things SLOs cannot see in time (certificate expiry in under 7 days, disk filling within hours, backups failing, a queue whose oldest message exceeds its freshness objective). Everything else goes to tickets or dashboards. Every page must be **actionable**, **urgent**, and have a **runbook** link.

### On-call that works

- A rotation with a primary and a secondary, handovers, and sustainable load (Google's SRE book suggests no more than about two incidents per 12-hour shift as a guideline).
- Review every page weekly: was it actionable? If not, fix or delete the alert.
- Runbooks: symptoms, dashboards, likely causes, safe mitigation steps (rollback, scale, flip a kill switch), escalation contacts.
- Compensate and respect on-call time; tired responders make worse decisions.

## Production checklist

- [ ] Each user-facing service has written SLIs and SLOs for availability and latency.
- [ ] An error budget policy is agreed with product owners.
- [ ] Paging alerts are multiwindow burn-rate alerts on SLOs, plus a short list of predictive alerts.
- [ ] Every paging alert links to a runbook and has been tested.
- [ ] Cause-based alerts (CPU, memory) go to dashboards or tickets, not pages.
- [ ] On-call load and alert quality are reviewed weekly.

## Common mistakes

- **Alerting on causes instead of symptoms.** High CPU that hurts nobody wakes someone up.
- **SLOs nobody uses.** A number on a wiki page with no policy and no alerting.
- **100% targets.** Impossible and freezes change; dependencies are less than 100% anyway.
- **Static thresholds on error rate.** Either page on every blip or miss slow burns.
- **Pages without runbooks.** The responder starts from zero every time.

## Summary

- SLIs measure good events over valid events from the user's view; SLOs set targets over a window.
- The error budget is 1 − SLO; a policy decides what happens when it runs out.
- Burn rate is spend speed; 14.4 over an hour consumes 2% of a 30-day budget.
- Page on multiwindow burn-rate alerts; send everything else to tickets.
- Every page is actionable, urgent and has a runbook; review alert quality weekly.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Google SRE book, chapter 4, [Service Level Objectives](https://sre.google/sre-book/service-level-objectives/), and chapter 6, [Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/).
- *The Site Reliability Workbook*, chapter 2, [Implementing SLOs](https://sre.google/workbook/implementing-slos/), and chapter 5, [Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/). The source of the burn-rate table above.
- Alex Hidalgo, *Implementing Service Level Objectives* (O'Reilly, 2020). A whole book on doing this well in an organisation.
- Rob Ewaschuk, [My Philosophy on Alerting](https://docs.google.com/document/d/199PqyG3UsyXlwieHaqbGiWVa8eMWi8zzAn0YfcApr8Q/edit) (Google, 2013). Short and influential.

### Watch

- Google, [The Art of SLOs](https://sre.google/resources/practices-and-processes/art-of-slos/): a free workshop with slides, a facilitator guide and exercises.

### Reference

- [OpenSLO specification](https://openslo.com/), [Sloth](https://sloth.dev/) and [Pyrra](https://github.com/pyrra-dev/pyrra) for SLOs as code.
- Prometheus, [Alerting rules](https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/) and [Alertmanager](https://prometheus.io/docs/alerting/latest/alertmanager/).
