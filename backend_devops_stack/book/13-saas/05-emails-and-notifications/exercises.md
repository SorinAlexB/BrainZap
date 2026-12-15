# Exercises: 13.5 Emails and notifications

1. **Easy: authenticate.** Configure SPF, DKIM and DMARC (p=none) for a test subdomain, send a message, and confirm all three pass in the headers.
2. **Medium: async sending.** Move the orders SaaS invitation email into a background job with an idempotency key, retries and a dead-letter queue.
3. **Medium: feedback loop.** Handle the provider's bounce and complaint webhooks and build a suppression list that the sender checks.
4. **Hard: notification service.** Build a notification service with per-user category and channel preferences, an in-app feed, email, and hourly digests that respect time zones.
