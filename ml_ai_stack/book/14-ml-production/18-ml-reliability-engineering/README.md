# 14.18 ML reliability engineering: SLOs, fallbacks and incidents

> Track: **Deep** · Time: ~90 min · Prerequisites: [14.6 Model serving](../06-model-serving/README.md), [14.8 Monitoring and drift](../08-monitoring-and-drift/README.md), [14.9 MLOps pipelines and CI/CD for models](../09-mlops-pipelines-and-ci-cd/README.md), [15.1 Reliable, scalable, maintainable systems](../../15-system-design/01-reliability-scalability-maintainability/README.md)
>
> You will be able to: define availability, latency, freshness and quality SLOs for a model service and turn them into an error budget, page on multiwindow burn rates instead of thresholds, detect quality loss before delayed labels arrive, design a fallback chain under a deadline and measure what it buys, plan kill switches and rollbacks by time to mitigate, and run a chaos experiment that removes a feature group.

**Origin.** Service level objectives and error budgets come from Google's site reliability engineering practice ([Beyer et al. 2016](#references)); multiwindow, multi-burn-rate alerting is described in the follow-up workbook ([Beyer et al. 2018](#references), chapter 5). Chaos engineering grew out of Netflix's Chaos Monkey and was written up as a discipline by [Basiri et al. (2016)](#references). Applying both to ML, where a service can be up and wrong at the same time, is the subject of *Reliable Machine Learning* ([Chen et al. 2022](#references)).

## Why this matters

A model service fails in more ways than a web service. It can return errors or time out, like any service. It can also answer quickly with stale features, an old model, or inputs it was never trained on, and every request still counts as a success on the dashboard. The team then learns from customers, or weeks later from labels. Reliability work for ML means writing down what "working" means for each of those ways, alerting on it without paging people for noise, and having a cheaper answer ready when the best one is not available.

## Intuition

Four kinds of service level indicators (SLIs) cover an ML service. Each needs a target (the SLO) and a window:

| SLI | Good event | Example SLO (30 days) | Where it is measured |
| --- | --- | --- | --- |
| availability | request answered without error | 99.9% | load balancer or service |
| latency | answered within the deadline | 99% under 150 ms | service |
| freshness | features and model younger than their limit | 99% of requests with features under 36 h, model under 30 days | feature store, registry ([14.17](../17-feature-pipelines-and-feature-stores/README.md)) |
| quality | prediction correct, once the label arrives | weekly accuracy at least 0.88 | label join ([14.8](../08-monitoring-and-drift/README.md)) |

The **error budget** is the part of the window the SLO allows to fail: 0.1% of requests for 99.9%. Spending it on a risky release is fine; running out of it freezes risky changes until reliability work catches up. The plan for keeping a service inside its budget looks like this:

```mermaid
flowchart LR
  subgraph SERVE["Request path"]
    REQ[Request]:::client
    GUARD{Inputs complete and fresh}:::risk
    M[Primary model]:::service
    S[Small fallback model]:::service
    R[Rule or default answer]:::service
  end
  subgraph WATCH["Measurement and response"]
    SLI[(SLI counters: errors, latency, freshness, quality)]:::data
    BURN{Burn rate over long and short window}:::risk
    PAGE[Page on-call]:::infra
    TICKET[Ticket for the team]:::infra
    FLAG[Kill switch and rollback]:::infra
  end
  REQ -->|"features from store"| GUARD
  GUARD -->|"yes"| M
  GUARD -.->|"no: feature group missing"| S
  M -.->|"error or timeout"| S
  S -.->|"error or timeout"| R
  M -->|"answer"| SLI
  S -->|"degraded answer"| SLI
  R -->|"degraded answer"| SLI
  SLI -->|"every minute"| BURN
  BURN -->|"fast burn"| PAGE
  BURN -->|"slow burn"| TICKET
  PAGE -->|"mitigate first"| FLAG
  FLAG -.->|"route all traffic to fallback or previous model"| M
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Every answer, degraded or not, is counted; the burn rate decides whether a human is woken, and the first human action is to mitigate, not to debug.*

## The idea, precisely

For a window with N requests of which B failed and an SLO target s:

```text
error budget         = (1 − s) · N            failures allowed in the window
budget used          = B / ((1 − s) · N)
burn rate over w     = (failures in w / requests in w) / (1 − s)
```

A burn rate of 1 spends exactly the budget over the SLO window; 14.4 spends a 30-day budget in about two days (30 / 14.4 ≈ 2.08), so one hour at that rate uses 2% of it. The workbook's paging rules fire when both a long and a short window exceed the factor: (1 h and 5 min above 14.4) or (6 h and 30 min above 6), and open a ticket for (3 days and 6 h above 1). The long window makes an alert significant; the short one makes it stop at most one short window (5 or 30 minutes) after the problem does, instead of hours later.

For a fallback chain with independent tiers that fail with probabilities f₁, f₂, …, the chance that nobody answers is about f₁·f₂·…, which is why a cheap second tier lifts availability by orders of magnitude. What it costs is quality: the expected quality is Σ (share answered by tier i) · (quality of tier i).

The harm of a bad model release grows with time: harmed requests ≈ request rate × (time to detect + time to mitigate). Detection is the alerting problem; mitigation is a kill switch or rollback that must take minutes, not a redeploy.

## Build it

The code is in [`src/ml_reliability.py`](src/ml_reliability.py). The service handles about 200 requests a minute for 30 days with an availability SLO of 99.9%.

### Step 1: an error budget

Two incidents happen: a hard outage on day 10 (20% of requests fail for 30 minutes) and a slow burn on day 20 (0.5% fail for 12 hours, five times the budgeted rate). There are also 40 one- or two-minute blips at 3% that fix themselves.

```python
import numpy as np
from ml_reliability import (MINUTES_PER_DAY, GuardedScorer, Incident, Tier, alert_episodes, auc,
                            burn_rate, detect_day, error_budget, evaluate_alerts, inject_outage,
                            make_credit_data, make_traffic, multiwindow_alert, quality_signals,
                            serve_with_fallbacks, threshold_alert)

D = MINUTES_PER_DAY
incidents = [Incident(10 * D + 600, 30, 0.20, "hard outage"),
             Incident(20 * D + 300, 720, 0.005, "slow burn")]
total, bad = make_traffic(incidents=incidents)
print(error_budget(total, bad, slo=0.999))
for inc in incidents:
    s = slice(inc.start_min, inc.start_min + inc.duration_min)
    print(f"{inc.name:<12} used {bad[s].sum() / ((1 - 0.999) * total.sum()):.1%} of the budget")
```

Expected output:

```text
{'requests': 8636580, 'allowed_failures': 8636, 'failures': 5625, 'budget_used': 0.651}
hard outage  used 14.1% of the budget
slow burn    used 7.7% of the budget
```

Thirty minutes of hard outage used about a seventh of the month's budget; twelve hours of slow burn used about half as much. The month ended inside the SLO with a third of the budget left, which the team may spend on releases.

### Step 2: page on burn rate, not on thresholds

Compare three alert rules on the same month: fire when the last 5 minutes are worse than the SLO, the same over 1 hour, and the multiwindow burn-rate rules for paging.

```python
for name, fire in [("5-min threshold", threshold_alert(total, bad, 0.999)),
                   ("1-hour threshold", burn_rate(total, bad, 60, 0.999) > 1),
                   ("multiwindow burn rate", multiwindow_alert(total, bad, 0.999))]:
    print(f"{name:<22} {evaluate_alerts(fire, incidents)}")
```

Expected output:

```text
5-min threshold        {'pages': 352, 'false_pages': 350, 'minutes_to_detect': {'hard outage': 0, 'slow burn': 0}}
1-hour threshold       {'pages': 42, 'false_pages': 40, 'minutes_to_detect': {'hard outage': 0, 'slow burn': 12}}
multiwindow burn rate  {'pages': 1, 'false_pages': 0, 'minutes_to_detect': {'hard outage': 3, 'slow burn': None}}
```

The 5-minute threshold pages 350 times for blips nobody can act on, and on-call learns to ignore it. The 1-hour threshold still pages 40 times. The burn-rate rules page once, three minutes into the real outage, and never for blips: a 2-minute blip at 3% raises the 1-hour error ratio only to about 0.14%, a burn rate of about 1.4, far below 14.4. They also do not page for the slow burn, which is right: a 5× burn would take six days to empty the budget, so it deserves a ticket during working hours, not a 3 a.m. page.

### Step 3: slow burns become tickets

```python
ticket = multiwindow_alert(total, bad, 0.999, rules=((3 * D, 360, 1.0),))
print(evaluate_alerts(ticket, incidents))
```

Expected output:

```text
{'pages': 2, 'false_pages': 0, 'minutes_to_detect': {'hard outage': 12, 'slow burn': 536}}
```

The ticket rule (3 days and 6 hours above burn rate 1) catches the slow burn about nine hours in, and the hard outage too, without any page for noise. In practice you run the paging rules and the ticket rule together.

### Step 4: a quality SLO when labels are late

Availability is cheap to measure. Quality is not: here labels arrive 14 days after the prediction. On day 40 the world changes and accuracy falls from 0.90 to 0.82. Compare an alert on labelled accuracy with an alert on a proxy that needs no labels, the mean predicted score (both fire at three baseline standard deviations).

```python
q = quality_signals()
labelled = detect_day(q["correct"], baseline_days=30, k=3, direction=-1, available_from=q["day"] + 14)
proxy = detect_day(q["score_mean"], baseline_days=30, k=3, direction=+1)
print("accuracy drops on day 40")
print("labelled accuracy alert seen on day", labelled[0])
print("score-mean proxy alert seen on day ", proxy[0])
```

Expected output:

```text
accuracy drops on day 40
labelled accuracy alert seen on day 54
score-mean proxy alert seen on day  40
```

The proxy fires on the day of the change; the true quality SLI can only confirm it two weeks later. Use proxies (score distribution, input drift as in [14.8](../08-monitoring-and-drift/README.md), the share of requests served by fallbacks, business outcomes that arrive fast, such as clicks) for alerts, and the labelled metric for the SLO itself. A proxy can move without quality changing, so its alert opens an investigation, not a rollback by itself.

### Step 5: a fallback chain under a deadline

The primary model has a median latency of 45 ms with a long tail and fails 1% of calls. A small model runs in-process in about 8 ms; a rule answers in under a millisecond. Quality (accuracy) is 0.91, 0.86 and 0.70. The deadline is 150 ms. Unanswered requests count as quality 0.

```python
tiers = [Tier("model", 45, 0.5, 0.01, 0.91), Tier("small model", 8, 0.4, 0.002, 0.86),
         Tier("rule", 0.5, 0.2, 0.0, 0.70)]
print("model only          ", serve_with_fallbacks(tiers[:1], [150], deadline_ms=150))
print("chain, timeout 120  ", serve_with_fallbacks(tiers, [120, 25, 5], deadline_ms=150))
print("chain, timeout 80   ", serve_with_fallbacks(tiers, [80, 25, 5], deadline_ms=150))
```

Expected output:

```text
model only           {'availability': 0.982, 'p50_ms': 44.8, 'p99_ms': 129.0, 'quality': 0.8936, 'share': {'model': 0.982}}
chain, timeout 120   {'availability': 1.0, 'p50_ms': 44.7, 'p99_ms': 128.6, 'quality': 0.9082, 'share': {'model': 0.9651, 'small model': 0.0348, 'rule': 0.0001}}
chain, timeout 80    {'availability': 1.0, 'p50_ms': 44.7, 'p99_ms': 94.0, 'quality': 0.9032, 'share': {'model': 0.8663, 'small model': 0.1332, 'rule': 0.0005}}
```

The model alone misses about 1.8% of requests (errors and timeouts), an availability of 98.2%, well under a 99.9% SLO. With the chain almost every request is answered, and the overall quality rises even though some answers are worse, because a worse answer beats none. Lowering the primary's timeout from 120 to 80 ms cuts p99 latency but hands more traffic to the small model and lowers quality: the timeout is a quality-latency dial, set it with the product owner. Measure the share answered by each tier and alert when the fallbacks' share rises; a fallback that silently serves 30% of traffic for a week is an incident.

### Step 6: time to mitigate, kill switches and rollbacks

A bad model release harms requests until someone notices and then until traffic moves. At 200 requests a minute:

```python
rate = 200
for how, detect_min, mitigate_min in [("found by a customer, fixed by redeploy", 24 * 60, 45),
                                      ("paged by burn rate, fixed by redeploy", 5, 45),
                                      ("paged by burn rate, kill switch", 5, 1),
                                      ("canary with automatic rollback at 5%", 5, 1)]:
    harmed = rate * (detect_min + mitigate_min)
    if how.startswith("canary"):
        harmed *= 0.05
    print(f"{how:<40} {harmed:>8,.0f} requests harmed")
```

Expected output:

```text
found by a customer, fixed by redeploy    297,000 requests harmed
paged by burn rate, fixed by redeploy      10,000 requests harmed
paged by burn rate, kill switch             1,200 requests harmed
canary with automatic rollback at 5%           60 requests harmed
```

Detection and mitigation multiply: a fast page saves the day's damage, and a flag that moves traffic in a minute saves most of what is left. A kill switch is a runtime flag, read on every request, that routes to the fallback tier or the previous model version without a deploy; rollback works only if the previous model is still loaded or can start in minutes, so keep it warm and keep its features compatible. A canary ([14.9](../09-mlops-pipelines-and-ci-cd/README.md)) limits how many requests a bad version reaches at all.

### Step 7: chaos experiment, the feature service goes away

A credit model uses six features; two of them come from a separate bureau feature service. The client library fills missing values with 0. Inject a failure of that service for 30% of requests and compare the unguarded model with a guarded scorer that routes those requests to a fallback model trained without the bureau features.

```python
x, y = make_credit_data()
x_train, y_train, x_test, y_test = x[:10_000], y[:10_000], x[10_000:], y[10_000:]
scorer = GuardedScorer(remote_cols=[3, 4]).fit(x_train, y_train)
normal, _ = scorer.score(x_test)
broken = inject_outage(x_test, cols=[3, 4], share=0.3)
unguarded, _ = scorer.score(broken, guard=False)
guarded, used_fallback = scorer.score(broken)
print(f"true default rate {y_test.mean():.3f}")
print(f"normal         AUC {auc(y_test, normal)}  mean score {normal.mean():.3f}")
print(f"outage, fill 0 AUC {auc(y_test, unguarded)}  mean score {unguarded.mean():.3f}")
print(f"outage, guard  AUC {auc(y_test, guarded)}  mean score {guarded.mean():.3f}  fallback share {used_fallback.mean():.3f}")
```

Expected output:

```text
true default rate 0.274
normal         AUC 0.851  mean score 0.276
outage, fill 0 AUC 0.694  mean score 0.192
outage, guard  AUC 0.815  mean score 0.274  fallback share 0.296
```

With the default fill, every affected applicant looks like the lowest-risk bureau profile: AUC drops and the mean predicted risk falls well below the true rate, so a lender would approve risky loans with no error anywhere. The guard notices the missing group and uses a model that never relied on it: a smaller loss, honest scores, and a fallback-share metric that tells on-call exactly what happened. That is the purpose of a chaos experiment: find the silent failure in a planned test, with a hypothesis ("if the bureau service fails, scores stay calibrated and the fallback share alerts"), a limited blast radius, and an abort condition.

### Step 8: during and after an incident

The order of work in an ML incident:

```mermaid
sequenceDiagram
  participant A as Burn-rate alert
  participant O as On-call
  participant F as Flags and registry
  participant S as Model service
  participant T as Team
  A->>O: page with the SLO, burn rate and dashboard link
  O->>S: check fallback share, feature freshness, model version
  O->>F: flip kill switch or roll back to previous model
  F->>S: traffic moves in about a minute
  S-->>O: burn rate falls below the page threshold
  O->>T: incident note and timeline
  T->>T: blameless review within a week
  Note over T: actions get owners, for example add a freshness SLO or a guard
```

*Mitigate first, then diagnose; the review turns the incident into tests, guards and alerts that make the next one shorter.*

A short runbook for each alert names the likely causes in order (a feature pipeline failed, a model version changed, an upstream schema changed, traffic changed) with the one command or dashboard to check each, and the mitigation to apply. The blameless review records the timeline, time to detect and to mitigate, what made the impact bigger, and actions with owners. Count incidents by cause: if most are feature pipelines, invest there, not in the model.

## Use it

In production the SLI counters live in a metrics system and the burn rates are recording rules. The rolling sums in `burn_rate` are what `pandas` computes with `rolling`:

```python
import pandas as pd

errors, requests = pd.Series(bad), pd.Series(total)
pandas_burn = errors.rolling(60, min_periods=1).sum() / requests.rolling(60, min_periods=1).sum() / (1 - 0.999)
print("pandas matches:", np.allclose(pandas_burn.to_numpy(), burn_rate(total, bad, 60, 0.999)))
print("burn-rate pages:", alert_episodes(multiwindow_alert(total, bad, 0.999)))
```

Expected output:

```text
pandas matches: True
burn-rate pages: [(15003, 15058)]
```

The single page lasts from minute 15,003 to 15,058: from three minutes after the outage began until 28 minutes after it ended, when the 30-minute companion window of the 6-hour rule clears.

With Prometheus, the same rule for the 1-hour and 5-minute pair is a recording rule per window and one alert:

```yaml
groups:
  - name: model-slo
    rules:
      - record: model:error_ratio:rate1h
        expr: sum(rate(model_requests_errors_total[1h])) / sum(rate(model_requests_total[1h]))
      - record: model:error_ratio:rate5m
        expr: sum(rate(model_requests_errors_total[5m])) / sum(rate(model_requests_total[5m]))
      - alert: ModelErrorBudgetFastBurn
        expr: model:error_ratio:rate1h > (14.4 * 0.001) and model:error_ratio:rate5m > (14.4 * 0.001)
        labels:
          severity: page
        annotations:
          summary: "Model service is burning its 30-day error budget at more than 14.4x"
```

Tools such as Sloth and Pyrra generate these rules from a short SLO definition, and OpenSLO is a vendor-neutral format for writing SLOs down (as of late 2026). Feature flags for kill switches come from the same systems used for product flags (for example OpenFeature-compatible providers); what matters is that the flag is read per request and changing it needs no deploy.

## Common mistakes

- **Only availability and latency SLOs.** A model can be up, fast and wrong. Add freshness (features and model age) and a quality SLO, with proxies for alerting while labels are late.
- **Paging on thresholds.** Every blip pages, on-call stops reading pages, and the real outage is missed. Page on multiwindow burn rates; send slow burns to tickets.
- **Counting fallback answers as normal successes without watching them.** Measure the share by tier and alert when it rises.
- **Filling missing features with a default and scoring anyway.** The model returns confident nonsense. Detect missing groups and route to a fallback trained without them.
- **Rollback that needs a deploy.** Keep the previous model warm and compatible, and switch with a flag.
- **Debugging before mitigating.** Move traffic first, investigate after.
- **Chaos without a hypothesis or an abort switch.** A chaos experiment states what should stay true, limits the blast radius, and stops automatically when the SLO burns.

## Summary

- Four SLIs cover an ML service: availability, latency, freshness, quality. Targets and windows turn them into an error budget.
- Page on multiwindow burn rates (1 h and 5 min above 14.4, 6 h and 30 min above 6); ticket on 3 days and 6 h above 1. Here thresholds paged 350 times, burn rates once.
- Labelled quality comes late; alert on proxies and confirm with labels.
- A fallback chain (model, small model, rule) under a deadline raised availability from 98.2% to nearly 100% and overall quality with it; the timeout trades quality against latency.
- Harm ≈ rate × (time to detect + time to mitigate): fast pages and per-request kill switches multiply.
- Chaos experiments find silent failures: a missing feature group filled with zeros cut AUC and under-stated risk; a guard with a fallback model kept scores honest.
- Mitigate first, review blamelessly, and turn each incident into guards, tests and alerts.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Beyer, B., Jones, C., Petoff, J., and Murphy, N. R. (eds.) (2016). *Site Reliability Engineering*. O'Reilly. Chapters 3 (embracing risk, error budgets) and 4 (service level objectives). https://sre.google/sre-book/table-of-contents/
- Beyer, B., Murphy, N. R., Rensin, D. K., Kawahara, K., and Thorne, S. (eds.) (2018). *The Site Reliability Workbook*. O'Reilly. Chapter 5 (alerting on SLOs). https://sre.google/workbook/alerting-on-slos/
- Basiri, A., et al. (2016). Chaos engineering. *IEEE Software* 33(3), 35–41. https://doi.org/10.1109/MS.2016.60
- Chen, C., Murphy, N. R., Parisa, K., Sculley, D., and Underwood, T. (2022). *Reliable Machine Learning: Applying SRE Principles to ML in Production*. O'Reilly.
- Breck, E., Cai, S., Nielsen, E., Salib, M., and Sculley, D. (2017). The ML test score: a rubric for ML production readiness and technical debt reduction. *IEEE Big Data 2017*.
- Sculley, D., et al. (2015). Hidden technical debt in machine learning systems. *NeurIPS 2015*.
- Lakshmanan, V., Robinson, S., and Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. Chapter 5 (resilient serving).
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. Chapter 8 (data distribution shifts and monitoring).
- OpenSLO specification. https://openslo.com/
