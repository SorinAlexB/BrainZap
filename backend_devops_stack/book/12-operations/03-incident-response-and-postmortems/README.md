# 12.3 Incident response and postmortems

> Track: **Core** · Time: ~15 min · Prerequisites: [12.2 SLOs, error budgets and alerting](../02-slos-and-alerting/README.md)
>
> You will be able to: declare and run an incident with clear roles, mitigate before diagnosing, communicate status, and write a blameless postmortem whose action items actually reduce risk.

## Why this matters

Every system has incidents. What distinguishes good teams is how quickly they detect, mitigate and learn. Unstructured responses waste the first critical minutes: five engineers debug in parallel, nobody updates customers, someone makes a risky change without telling the others, and the same failure happens again a month later because the follow-ups never got done.

## The essentials

### Declare early

Have clear criteria for declaring an incident (an SLO fast-burn page, a customer-visible failure, a security event, data at risk) and a low threshold: declaring is cheap, a late declaration is expensive. Define severities, for example:

| Severity | Example | Response |
| --- | --- | --- |
| SEV1 | Checkout down for all users; data loss; security breach | All hands, status page, leadership informed |
| SEV2 | Major feature degraded, or a subset of users affected | Incident team, status page if customer-visible |
| SEV3 | Minor degradation, workaround exists | Owning team during working hours |

### Roles (incident command)

```mermaid
flowchart TB
  Alert[Alert or customer report]:::client -->|"declare, set severity"| IC["Incident commander<br/>coordinates, decides, delegates"]:::service
  IC -->|"assigns"| OPS["Operations leads<br/>investigate, mitigate,<br/>announce each change"]:::service
  IC -->|"assigns"| COMMS["Communications lead<br/>status page, stakeholders,<br/>fixed cadence"]:::infra
  IC -->|"assigns"| SCR["Scribe<br/>timeline of observations,<br/>decisions, actions"]:::note
  OPS -->|"findings"| IC
  IC -->|"resolved"| PM["Blameless postmortem<br/>with owned action items"]:::data
  SCR -->|"timeline"| PM
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Separating command, hands-on work, communication and record keeping keeps a stressful incident coordinated and leaves a timeline for the postmortem.*

Adapted from the Incident Command System used by emergency services:

- **Incident commander (IC)**: coordinates, decides, delegates; does not debug. Keeps a clear picture of who is doing what.
- **Operations / subject-matter leads**: investigate and change the system, announcing every change before making it.
- **Communications lead**: status page and stakeholder updates at a fixed cadence (for example every 30 minutes, even when there is nothing new).
- **Scribe**: keeps a timeline in the incident channel (what was observed, decided and done, with times).

For small teams one person may hold several roles, but the IC role should be explicit.

### Mitigate first, diagnose later

The goal during the incident is to stop the user impact, not to find the root cause. Standard mitigations, roughly in order of preference:

1. **Roll back** the latest deploy or config change (most incidents follow a change).
2. **Flip a feature flag** or kill switch off.
3. **Shift traffic** away from a bad zone, region or instance.
4. **Scale up** or shed load.
5. **Restore** from backup, as a last resort for data issues.

Ask early: "what changed?". Deploy markers on dashboards and a change log make this a one-minute question.

### Communicate

One incident channel. Status updates that say: what is affected, what users see, what we are doing, when the next update comes. Write for the reader; no internal jargon on public status pages.

### After the incident: blameless postmortems

A postmortem is written for every significant incident (and for near misses worth learning from). **Blameless** means assuming people acted reasonably with the information they had; asking "how did the system make this possible?" rather than "who did it?". People who fear blame hide information, and then the organisation stops learning.

A useful structure:

- Summary and impact (duration, users affected, SLO budget consumed).
- Timeline (detection, escalation, mitigation, resolution), with times.
- Contributing factors: usually several, technical and organisational. Prefer "contributing factors" over a single "root cause"; complex systems rarely fail for one reason.
- What went well, what went poorly, where we got lucky.
- Action items: specific, owned, prioritised, tracked to completion. Favour ones that prevent a class of failures (a guardrail, an automated check, a safer default) over "be more careful".

Review postmortems in a regular meeting, share them widely, and track action-item completion.

### Practise

Run **game days**: simulate an incident (kill a dependency in staging, fail over a database) and walk through detection, response and recovery. Run tabletop exercises for scenarios you cannot simulate safely (region loss, credential leak). Practice reveals missing runbooks, permissions and dashboards when nothing is at stake.

## Production checklist

- [ ] Severity levels and declaration criteria are written down and known.
- [ ] Incident roles are defined; on-call engineers have practised being incident commander.
- [ ] Every service has runbooks with standard mitigations (rollback, flags, traffic shift).
- [ ] Dashboards show deploy and config-change markers.
- [ ] A status page and an update cadence exist for customer-visible incidents.
- [ ] Blameless postmortems are written for SEV1 and SEV2, reviewed, and their actions tracked to completion.
- [ ] Game days run at least quarterly.

## Common mistakes

- **Debugging before mitigating.** Users suffer while engineers chase the root cause.
- **Everyone investigating, nobody coordinating.** Conflicting changes make it worse.
- **Silence towards customers.** Missing updates cause more damage than the outage itself.
- **Blame.** People stop reporting, and the next incident is hidden longer.
- **Action items that never close.** The same incident repeats.

## Summary

- Declare early, with clear severities; an explicit incident commander coordinates.
- Mitigate first: roll back, flip flags, shift traffic; diagnose afterwards.
- Communicate on a fixed cadence in one channel and on the status page.
- Blameless postmortems focus on contributing factors and system fixes, tracked to completion.
- Practise with game days and tabletop exercises.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Google SRE book, chapters 14 [Managing Incidents](https://sre.google/sre-book/managing-incidents/) and 15 [Postmortem Culture: Learning from Failure](https://sre.google/sre-book/postmortem-culture/); *The Site Reliability Workbook*, chapter 9 [Incident Response](https://sre.google/workbook/incident-response/) and chapter 10 [Postmortem Culture](https://sre.google/workbook/postmortem-culture/).
- PagerDuty, [Incident Response Documentation](https://response.pagerduty.com/): an open, complete incident process you can adopt.
- John Allspaw, [Blameless PostMortems and a Just Culture](https://www.etsy.com/codeascraft/blameless-postmortems/) (Etsy Code as Craft, 2012).
- Richard I. Cook, [How Complex Systems Fail](https://how.complexsystems.fail/) (1998). Eighteen short points every operator should read.
- GitLab, [Postmortem of database outage of January 31](https://about.gitlab.com/blog/postmortem-of-database-outage-of-january-31/) (2017): a famous, candid public postmortem.

### Watch

- [SREcon conference talks](https://www.usenix.org/srecon) (USENIX): recordings are free on the USENIX site and YouTube; search for incident response and postmortem talks.

### Reference

- [Atlassian Incident Management Handbook](https://www.atlassian.com/incident-management/handbook).
- [Learning from Incidents](https://www.learningfromincidents.io/): a community on resilience engineering and incident analysis.
