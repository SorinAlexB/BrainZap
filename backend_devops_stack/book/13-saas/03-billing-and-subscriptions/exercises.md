# Exercises: 13.3 Billing, subscriptions and metering

1. **Easy: entitlements.** Replace every plan-name check in the orders SaaS with an entitlement check, and add a per-organisation override.
2. **Medium: webhook handler.** Integrate the provider's test mode: hosted checkout, a signature-verified idempotent webhook handler, and a test that sends the same event twice and out of order.
3. **Medium: dunning.** Use test clocks (or the sandbox) to simulate a trial ending and a failed renewal, and check the banner, emails, grace period and restriction.
4. **Hard: metering.** Meter API calls per organisation with idempotency keys, aggregate hourly, report to the provider, show usage in the UI with an alert at 80 percent, and reconcile totals.
