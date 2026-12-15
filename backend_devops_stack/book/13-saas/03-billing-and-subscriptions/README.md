# 13.3 Billing, subscriptions and metering

> Track: **Deep** · Time: ~20 min · Prerequisites: [13.2 Accounts, organisations and roles](../02-accounts-organisations-and-roles/README.md), [3.3 gRPC, GraphQL and webhooks](../../03-backend-services/03-grpc-graphql-and-webhooks/README.md)
>
> You will be able to: model plans, subscriptions and entitlements, integrate a billing provider through webhooks without losing or double-counting events, meter usage for usage-based pricing, and handle failed payments, upgrades and taxes.

## Why this matters

Billing is where a SaaS turns into a business, and it is unforgiving: a lost webhook means a paying customer locked out, a double-counted event means an angry refund request, and a wrong tax rule means a letter from a tax authority. Almost nobody should build payment processing, card storage or tax calculation; but every SaaS has to integrate them well, and the integration is real engineering.

## The essentials

### The model

| Concept | Meaning | Owner |
| --- | --- | --- |
| Product and price | What is sold and how it is charged (flat, per seat, tiered, per unit of usage) | Billing provider, mirrored in code |
| Customer | The paying party, usually the organisation ([13.2](../02-accounts-organisations-and-roles/README.md)) | Both, linked by provider id |
| Subscription | A customer on one or more prices, with status (trialing, active, past due, cancelled) | Billing provider is the source of truth |
| Invoice and payment | The bill for a period and its settlement | Billing provider |
| Entitlement | What the customer may use now: features, limits, seats | Your app, derived from the subscription |

The key design rule: **your application checks entitlements, never plan names.** Code asks `can(org, "sso")` or `limit(org, "projects")`; a single mapping turns subscriptions into entitlements. Then pricing changes, grandfathered plans and custom enterprise deals do not touch feature code.

### Provider integration

Use a billing provider (Stripe Billing, Chargebee, Paddle and others) or a merchant of record (Paddle, Lemon Squeezy), which also takes legal responsibility for sales tax and VAT. Card data then never touches your servers, which keeps you in the lightest PCI DSS scope.

```mermaid
sequenceDiagram
  participant U as User
  participant App as Orders SaaS
  participant P as Billing provider
  participant W as Webhook handler
  participant DB as Database
  U->>App: choose Pro plan
  App->>P: create checkout session for org 42
  P-->>U: hosted checkout page, card entered there
  P->>W: subscription created event (signed)
  W->>W: verify signature, check event id not seen
  W->>DB: store subscription, recompute entitlements
  W-->>P: 200 OK
  Note over P,W: on failure the provider retries for days
  P->>W: invoice payment failed event
  W->>DB: mark past due, start grace period, email owner
  App->>DB: check entitlements on each request
```

*The provider owns money and subscription state; the app reacts to signed, deduplicated webhook events and derives entitlements from them.*

Webhook rules (see also [3.3](../../03-backend-services/03-grpc-graphql-and-webhooks/README.md)):

- **Verify signatures** and reject old timestamps.
- **Be idempotent**: store processed event ids; the same event can arrive twice.
- **Do not trust order**: events may arrive out of order; on each event, fetch the current subscription from the provider or compare timestamps before updating.
- **Respond fast** and do heavy work in a background job ([3.5](../../03-backend-services/05-queues-and-background-jobs/README.md)).
- **Reconcile**: a nightly job compares your subscriptions with the provider's and alerts on differences, because some webhook will be lost eventually.

### Usage-based pricing and metering

Charging per API call, per GB or per AI token ([8.4](../../08-system-design/04-ai-features-in-backend-services/README.md)) needs a metering pipeline:

1. Record each billable event with an **idempotency key**, tenant id, quantity and timestamp in a durable store (an append-only table or a stream, [4.9](../../04-data/09-streams-batch-and-analytics/README.md)).
2. Aggregate per tenant and period; send totals (or events) to the provider's metering API.
3. Show customers their current usage and projected bill, and let them set spend alerts or caps.
4. Close the period: late events go to the next invoice or a documented adjustment, never silently dropped.

Metering must be exactly-once in effect: duplicates overcharge, losses undercharge. Use idempotency keys end to end and reconcile totals against the source.

### Lifecycle details

- **Trials**: with or without a card; decide what happens at the end (downgrade to free, or pause).
- **Upgrades and downgrades**: upgrades usually apply now with proration; downgrades at period end. Check limits before downgrading (more seats than the new plan allows).
- **Failed payments (dunning)**: provider retries, emails to the billing owner, a grace period with a banner, then restricted access, never immediate data deletion.
- **Cancellation**: keep data for a stated period, offer export ([6.11](../../06-security/11-compliance-as-code-and-privacy/README.md)).
- **Taxes**: VAT, GST and US sales tax depend on where the customer is; use the provider's tax product or a merchant of record and collect billing addresses and tax ids.

## In practice

An entitlement check that keeps plan names out of feature code:

```python
PLAN_ENTITLEMENTS = {
    "free":  {"projects": 3,    "sso": False, "api_calls_month": 10_000},
    "pro":   {"projects": 50,   "sso": False, "api_calls_month": 1_000_000},
    "team":  {"projects": None, "sso": True,  "api_calls_month": 5_000_000},
}

def entitlements(org) -> dict:
    base = dict(PLAN_ENTITLEMENTS[org.plan_key])
    base.update(org.entitlement_overrides or {})   # custom enterprise deals
    if org.subscription_status == "past_due" and org.grace_expired():
        base["write_access"] = False
    return base

def require(org, feature):
    if not entitlements(org).get(feature):
        raise PaymentRequired(feature)   # API returns 402 with an upgrade link
```

## Production checklist

- [ ] Card data is handled only by the provider's hosted pages or elements.
- [ ] Webhooks are signature-verified, idempotent, order-tolerant and reconciled nightly.
- [ ] Features check entitlements, with overrides for custom deals.
- [ ] Usage events carry idempotency keys, and customers can see usage and set alerts.
- [ ] Dunning, grace periods, downgrades and cancellation are designed and tested with the provider's test clocks or sandbox.
- [ ] Tax is calculated by the provider or a merchant of record.

## Common mistakes

- **`if plan == "pro"` everywhere.** Every pricing change becomes a code change.
- **Treating the redirect after checkout as proof of payment.** Only the signed webhook or an API check is proof.
- **Non-idempotent webhooks.** A retried event creates a second subscription or credits twice.
- **Metering from logs.** Logs are sampled and dropped; bill from a durable, deduplicated store.
- **Locking customers out at the first failed payment.** Cards expire all the time; give a grace period.

## Summary

- The billing provider owns money and subscription state; your app owns entitlements.
- Integrate through verified, idempotent webhooks plus reconciliation.
- Usage-based billing needs an exactly-once metering pipeline and usage visibility for customers.
- Design trials, proration, dunning, cancellation and taxes before launch.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Stripe documentation, [How subscriptions work](https://docs.stripe.com/billing/subscriptions/overview), [Usage-based billing](https://docs.stripe.com/billing/subscriptions/usage-based) and [Receive events with webhooks](https://docs.stripe.com/webhooks).
- Stripe, [Usage metering: how it works](https://stripe.com/resources/more/usage-metering).

### Watch

- [How Anthropic treats pricing as a product](https://stripe.com/it-ch/sessions/2026/how-anthropic-treats-pricing) (Stripe Sessions 2026).

### Reference

- [PCI DSS document library](https://www.pcisecuritystandards.org/document_library/) (scope for SaaS using hosted payment pages).
- [Stripe test clocks](https://docs.stripe.com/billing/testing/test-clocks) for testing renewals, trials and dunning.
