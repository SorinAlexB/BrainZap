# Exercises: 10.2 Serverless and platforms as a service

1. **Easy: cost model.** Estimate the monthly cost of the orders API on Lambda plus API Gateway, on Cloud Run, and on a small always-on container service, at current and 10x traffic.
2. **Medium: deploy a container.** Deploy the orders API to Cloud Run, App Runner or Azure Container Apps with infrastructure as code, minimum instances 0, and measure cold start p99.
3. **Medium: idempotent worker.** Build the SQS email function with deduplication, partial batch failures and a dead-letter queue alarm, then inject failures to prove only failed messages retry.
4. **Hard: protect the database.** Load-test a function that writes to PostgreSQL until connections run out, then add a pooler and reserved concurrency and repeat.
