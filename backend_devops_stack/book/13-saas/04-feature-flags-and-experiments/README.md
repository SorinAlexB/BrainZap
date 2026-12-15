# 13.4 Feature flags and experiments

> Track: **Deep** · Time: ~20 min · Prerequisites: [9.5 Continuous delivery and deployment strategies](../../09-delivery/05-continuous-delivery-and-deployment-strategies/README.md), [12.1 Observability](../../12-operations/01-observability/README.md)
>
> You will be able to: separate deploying code from releasing features, choose the right kind of flag, roll features out by tenant or percentage with a kill switch, run an A/B experiment that gives a trustworthy answer, and keep flag debt under control.

## Why this matters

Trunk-based development and frequent deploys ([9.5](../../09-delivery/05-continuous-delivery-and-deployment-strategies/README.md)) only work if unfinished or risky features can ship switched off. Feature flags give that, plus per-customer releases, instant kill switches during incidents, and experiments that measure whether a change actually helped. Used carelessly, they become thousands of stale `if` statements nobody dares remove.

## The essentials

### Kinds of flags

Pete Hodgson's well-known article on feature toggles sorts them by how long they live and how dynamic they are:

| Kind | Purpose | Lifetime | Example |
| --- | --- | --- | --- |
| Release flag | Hide unfinished work on trunk | Days to weeks | `new-checkout` |
| Ops flag (kill switch) | Turn off a costly or risky path under load | Long-lived | `disable-recommendations` |
| Permission or entitlement flag | Enable features per plan or tenant | Long-lived, better as entitlements ([13.3](../03-billing-and-subscriptions/README.md)) | `beta-ai-summary` |
| Experiment flag | Split users into variants to measure an effect | Weeks | `pricing-page-v2` |

Short-lived flags need an owner and an expiry date; long-lived ones need to be documented like configuration.

### How flag evaluation works

```mermaid
flowchart LR
  Dev[Engineer or product owner]:::client -->|"change rules, audited"| Ctl[Flag service:<br/>rules and targeting]:::infra
  Ctl -->|"streams rule updates"| SDK[SDK inside orders API,<br/>rules cached in memory]:::service
  Req[Request with context:<br/>user, org, plan, region]:::client -->|"evaluate locally"| SDK
  SDK -->|"variant A or B"| Code[Feature code path]:::service
  SDK -->|"exposure event"| An[(Analytics or warehouse)]:::data
  Ctl -.->|"flag service down"| Def[SDK uses last known rules<br/>or safe default]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Server-side SDKs evaluate cached rules locally, so a flag check costs microseconds and an outage of the flag service falls back to the last known rules or a safe default.*

- **Targeting**: by tenant (internal org first, then beta customers), by percentage (hashing a stable id so the same user always gets the same variant), by region or plan.
- **Progressive rollout**: 1, 5, 25, 50, 100 percent while watching error rates and SLOs ([12.2](../../12-operations/02-slos-and-alerting/README.md)); roll back by changing the rule, not redeploying.
- **Tools**: hosted services (LaunchDarkly, Statsig and others), open source (Unleash, Flagsmith, GrowthBook), and the vendor-neutral **OpenFeature** API so code does not depend on one vendor.
- **Client-side flags** are visible to users; never put secrets or unreleased plans in flag names or payloads sent to the browser.

### Experiments that give trustworthy answers

An A/B test compares variants on a metric chosen beforehand:

1. **Hypothesis and primary metric** (conversion to paid, orders per week) plus guardrail metrics (latency, errors, refunds).
2. **Randomisation unit**: user or organisation; for B2B SaaS, randomise by organisation so colleagues see the same product.
3. **Sample size and duration** from a power calculation, decided in advance; run full weeks to cover weekly cycles.
4. **No peeking**: stopping as soon as the result looks significant inflates false positives, unless you use sequential testing methods designed for it.
5. **Check the split** (sample ratio mismatch): if a 50/50 test shows 53/47, something is broken; do not trust the result.
6. **Decide and clean up**: ship the winner, remove the flag and losing code.

Ron Kohavi, Diane Tang and Ya Xu's *Trustworthy Online Controlled Experiments* is the standard reference on these pitfalls.

## In practice

Flag checks through OpenFeature, with a stable targeting key and a safe default:

```typescript
import { OpenFeature } from "@openfeature/server-sdk";

const flags = OpenFeature.getClient("orders-api");

export async function checkoutHandler(req, res) {
  const ctx = {
    targetingKey: req.org.id,          // org-level rollout and experiments
    plan: req.org.plan,
    region: req.org.region,
  };
  const useNewCheckout = await flags.getBooleanValue("new-checkout", false, ctx);
  return useNewCheckout ? newCheckout(req, res) : legacyCheckout(req, res);
}
```

Flag hygiene: every release or experiment flag gets an owner and a removal date in the flag service, a lint rule or scheduled job lists flags at 100 percent for more than 30 days, and removing them is part of the definition of done.

## Production checklist

- [ ] Deploy and release are separate: risky features ship dark behind a release flag.
- [ ] Flags are evaluated server-side from cached rules with safe defaults when the flag service is unavailable.
- [ ] Rollouts are progressive and watched against SLOs, with kill switches for costly paths.
- [ ] Flag changes are audited and permissioned like production config.
- [ ] Experiments have a pre-registered metric, sample size and guardrails, and check sample ratio mismatch.
- [ ] Stale flags are reported and removed on a schedule.

## Common mistakes

- **Flags without owners or expiry.** The codebase fills with dead branches and untested combinations.
- **Random assignment per request.** Users flip between variants; hash a stable id.
- **Peeking and stopping early.** The "win" is often noise.
- **Plans as flags forever.** Use entitlements for what customers pay for.
- **Flag service on the critical path.** A remote call per check adds latency and a new outage source.

## Summary

- Feature flags separate deploy from release and enable progressive rollouts and kill switches.
- Choose the flag kind deliberately and give short-lived flags owners and expiry dates.
- Evaluate locally with safe defaults; prefer OpenFeature to avoid lock-in.
- Experiments need a hypothesis, power, stable randomisation, guardrails and discipline about peeking.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Pete Hodgson, [Feature Toggles (aka Feature Flags)](https://martinfowler.com/articles/feature-toggles.html) (martinfowler.com).
- Ron Kohavi, Diane Tang and Ya Xu, *Trustworthy Online Controlled Experiments* (Cambridge University Press, 2020).

### Watch

- Edson Yanaga, [Feature toggles and hypothesis-driven development](https://developers.redhat.com/videos/youtube/Ob_jpoWRCwg) (DevNation Tech Talk).

### Reference

- [OpenFeature](https://openfeature.dev/docs/reference/intro), [Unleash](https://docs.getunleash.io/), [GrowthBook](https://docs.growthbook.io/).
