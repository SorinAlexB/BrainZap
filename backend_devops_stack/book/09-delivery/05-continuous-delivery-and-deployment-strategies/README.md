# 9.5 Continuous delivery and deployment strategies

> Track: **Core** · Time: ~20 min · Prerequisites: [9.3 Continuous integration](../03-continuous-integration-with-github-actions/README.md)
>
> You will be able to: distinguish continuous delivery from continuous deployment, choose between rolling, blue-green and canary deployments, separate deploy from release with feature flags, plan rollbacks including database changes, and measure delivery with the DORA metrics.

## Why this matters

Most incidents are caused by changes (chapter 0.2). The answer is not to change less, but to make each change small, observable and reversible. Teams that deploy many times a day with automated canaries and one-click rollback have fewer and shorter incidents than teams with monthly release weekends, and the DORA research has shown for years that speed and stability go together rather than trading off.

## The essentials

### Delivery versus deployment

- **Continuous delivery**: every change that passes the pipeline is releasable, and deploying is a push-button decision.
- **Continuous deployment**: every change that passes is deployed to production automatically, with no human step.

Both rest on the same pipeline: build once, deploy the same artifact to staging, run checks, deploy to production gradually, watch, and roll back automatically if health degrades.

### Deployment strategies

| Strategy | How | Rollback | Cost | Watch out for |
| --- | --- | --- | --- | --- |
| Recreate | Stop old, start new | Redeploy old | Cheapest | Downtime |
| Rolling | Replace instances a few at a time | Roll back the same way | No extra capacity (or a little surge) | Old and new run together; slow rollback |
| Blue-green | Start a full new environment, switch traffic at once | Switch back instantly | Double capacity during deploy | Database must work with both; all users hit the new version at once |
| Canary | Send a small share of traffic (1%, 5%, 25% ...) to the new version, compare metrics, then continue or abort | Shift traffic back | Small | Needs good metrics and enough traffic to judge |

Canaries are the default for important services: they limit the blast radius of a bad change to a small fraction of users for a few minutes. Automate the analysis: compare error rate and latency of canary versus baseline, and abort when they diverge (tools: Argo Rollouts, Flagger, Spinnaker's Kayenta, or your cloud's deployment service).

```mermaid
flowchart LR
  D[Deploy canary to 5% of traffic]:::service -->|"watch metrics"| W{"Error rate and p99<br/>within limits for 10 min?"}:::service
  W -->|"yes"| I[Increase to 25%, 50%, 100%]:::service
  I -->|"each step re-checked"| W
  W -->|"no"| R[Abort: route all traffic to stable]:::risk
  R -->|"alert and investigate"| N[Postmortem or fix forward]:::note
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*A canary exposes a new version to a small share of users and promotes it only while its metrics stay healthy; any breach routes everyone back to the stable version.*

### Separate deploy from release: feature flags

A **deploy** puts code on servers; a **release** exposes behaviour to users. Feature flags decouple them: merge and deploy code with the feature off, then turn it on for internal users, a percentage of customers, or one region, and off again in seconds without a deploy. Kinds of flags: release toggles (short-lived), experiment toggles, operational kill switches (long-lived, for degrading features under load), and permission toggles.

Flags are debt: remove release flags once the feature is fully on, and keep an inventory with owners and expiry dates. OpenFeature is a CNCF standard API for flag evaluation across vendors and open-source backends.

### Rollback and roll-forward

- Keep the previous artifact ready; rollback should be one command or one click and take minutes.
- Practise it. An untested rollback is a hope.
- **Database changes make rollback hard.** With expand-and-contract migrations (chapter 4.2), the schema always supports both the old and new code, so you can roll the code back freely. Destructive migrations (drop, rename) happen in a later deploy, once you no longer need to roll back.
- Sometimes rolling forward with a fix is faster, but decide by time: if a fix is not ready in minutes, roll back.

### Progressive delivery and environments

Use few long-lived environments: typically a staging environment as close to production as possible, plus production split into stages (one region or cell first, then the rest). Ephemeral preview environments per pull request help for frontends and integration testing. Deploy at times when the owning team is around to watch, and avoid big-bang releases before weekends and holidays.

### Measuring delivery: the DORA metrics

DORA (DevOps Research and Assessment) measures software delivery performance with five metrics (as of 2025; the original four were extended with rework rate):

| Metric | Measures |
| --- | --- |
| Change lead time | Time from commit to running in production |
| Deployment frequency | How often you deploy to production |
| Failed deployment recovery time | How long to recover from a deployment that fails in production |
| Change fail rate | Share of deployments that cause a failure needing immediate intervention |
| Deployment rework rate | Share of deployments that are unplanned, made to fix a production problem |

Use them to see trends for a team or service, not to compare or rank people.

## Production checklist

- [ ] Every main-branch commit can be deployed by one action (or is deployed automatically).
- [ ] Production deploys are gradual (canary or rolling) with automated health checks that can abort.
- [ ] Rollback takes minutes, is one action, and has been practised.
- [ ] Database migrations are backward compatible with the previous release.
- [ ] Risky features ship dark behind flags; flags have owners and expiry dates.
- [ ] Kill switches exist for non-essential, expensive features.
- [ ] DORA metrics are measured for the service and reviewed by the team.

## Common mistakes

- **Big, infrequent releases.** Many changes at once: high risk, hard to find the cause.
- **Canaries without analysis.** Someone watches a dashboard for a minute and clicks continue.
- **Rollbacks blocked by migrations.** The new code dropped a column the old code needs.
- **Flags that never die.** Hundreds of stale flags make the code unreadable and untestable.
- **Using DORA metrics as targets for individuals.** People optimise the number instead of the outcome.

## Summary

- Continuous delivery keeps every change releasable; continuous deployment releases automatically.
- Canary deployments with automated analysis limit the blast radius of bad changes.
- Feature flags separate deploy from release and provide kill switches; clean them up.
- Fast, practised rollback depends on backward-compatible database migrations.
- Measure delivery with the five DORA metrics, for trends, not for ranking.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Jez Humble and David Farley, *Continuous Delivery* (Addison-Wesley, 2010).
- Nicole Forsgren, Jez Humble and Gene Kim, *Accelerate* (IT Revolution, 2018).
- Pete Hodgson, [Feature Toggles (aka Feature Flags)](https://martinfowler.com/articles/feature-toggles.html) (martinfowler.com, 2017).
- Betsy Beyer et al. (eds.), [*The Site Reliability Workbook*](https://sre.google/workbook/table-of-contents/) (O'Reilly, 2018), free online; chapter 16, "Canarying Releases".
- Gene Kim, Kevin Behr and George Spafford, *The Phoenix Project* (IT Revolution, 2013). A novel about why DevOps matters; a quick, memorable read.

### Watch

- Dave Farley, [Continuous Delivery YouTube channel](https://www.youtube.com/@ContinuousDelivery).

### Reference

- DORA, [software delivery performance metrics](https://dora.dev/guides/dora-metrics/) and the annual State of DevOps reports at [dora.dev](https://dora.dev/).
- [Argo Rollouts](https://argoproj.github.io/argo-rollouts/) and [Flagger](https://flagger.app/) for automated canaries on Kubernetes.
- [OpenFeature](https://openfeature.dev/).
