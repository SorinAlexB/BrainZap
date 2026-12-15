# Part 2: Building backend services

The core of backend work: a service that starts, configures itself, answers health checks and shuts down cleanly; APIs that clients can rely on, including when they retry; databases used well; caches and queues where they help; and tests that catch real bugs. The orders service from Part 0 grows up here.

## What you will be able to do

- Structure a service for production: configuration, health checks, graceful shutdown, structured logs.
- Design HTTP APIs with correct methods, status codes, pagination, versioning and idempotency keys.
- Choose between REST, gRPC, GraphQL and webhooks for a given client.
- Use PostgreSQL well: indexes, transactions, connection pools, and zero-downtime migrations.
- Add a cache and a queue, and know their failure modes.
- Write a test suite that is fast and catches integration bugs.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 2.1 | [Anatomy of a production service](01-anatomy-of-a-production-service/README.md) | Core | ~35 min |
| 2.2 | [HTTP API design](02-http-api-design/README.md) | Core | ~45 min |
| 2.3 | [gRPC, GraphQL and webhooks](03-grpc-graphql-and-webhooks/README.md) | Core | ~35 min |
| 2.4 | [Relational databases in production](../04-databases/02-postgres-in-production/README.md) | Core | ~45 min |
| 2.5 | [Choosing a datastore: key-value, document, wide-column, search](../04-databases/04-choosing-a-datastore/README.md) | Deep | ~35 min |
| 2.6 | [Caching](04-caching/README.md) | Core | ~35 min |
| 2.7 | [Queues, background jobs and event logs](05-queues-and-background-jobs/README.md) | Core | ~40 min |
| 2.8 | [Testing backend services](../02-programming-craft/07-testing-strategy/README.md) | Core | ~35 min |
