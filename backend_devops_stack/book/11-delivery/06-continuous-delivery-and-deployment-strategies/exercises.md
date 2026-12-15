# Exercises: 11.6 Continuous delivery and deployment strategies

1. **Easy: strategy per service.** For the orders API, the background workers and the database migration job, choose a deployment strategy and say how you would roll back each.
2. **Medium: a feature flag.** Add an OpenFeature-compatible flag (with a local file or flagd provider) around "cancel order". Turn it on for 10% of customers by customer ID hash and show the split in logs.
3. **Medium: DORA for yourself.** From your repository's history and deploy log (or CI runs), compute deployment frequency and change lead time for the last month. What is the single biggest delay between commit and production?
4. **Hard: an automated canary.** In a kind cluster, deploy the orders service with Argo Rollouts and a Prometheus-based analysis that aborts when the 5xx rate of the canary exceeds 1%. Deploy a version that fails 10% of requests and watch it abort.
