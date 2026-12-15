# 10.2 Serverless and platforms as a service

> Track: **Deep** · Time: ~20 min · Prerequisites: [10.1 Cloud fundamentals](../01-cloud-fundamentals/README.md), [9.1 Containers and Docker](../../09-delivery/01-containers-and-docker/README.md)
>
> You will be able to: place functions, serverless containers and platforms as a service on the spectrum of control versus operations, design event-driven functions that are idempotent and safe under retries, handle cold starts, concurrency and database connections, and estimate when serverless stops being the cheap option.

## Why this matters

Most teams do not need to run servers or clusters. A platform that takes a container or a function and handles scaling, patching, TLS and load balancing lets a small team ship a production SaaS with little operations work. The trade-offs are real, though: execution limits, cold starts, per-request pricing that grows with traffic, vendor-specific events, and new failure modes such as retry storms and connection exhaustion.

## The essentials

### The spectrum

| Option | You provide | Platform handles | Examples |
| --- | --- | --- | --- |
| **PaaS** | Code or a container, a few settings | Builds, deploys, scaling, TLS, logs | Heroku, Render, Fly.io, Railway, Google App Engine, Azure App Service |
| **Serverless containers** | A container image | Scale to zero, request routing, autoscaling | Google Cloud Run, AWS App Runner and Fargate, Azure Container Apps |
| **Functions (FaaS)** | A handler function | Everything, billed per invocation and duration | AWS Lambda, Google Cloud Run functions, Azure Functions, Cloudflare Workers |
| **Edge functions** | Small handlers running near users | Global distribution, very fast start | Cloudflare Workers, Vercel and Netlify edge functions, Lambda@Edge |
| **Managed services** | Configuration | Databases, queues, auth, storage | DynamoDB, SQS, Firestore, Supabase |

Serverless containers are often the sweet spot for web APIs: a normal container (no rewrite, runs locally), scale to zero, and no cluster to operate. Functions shine for glue and events.

### Event-driven functions

```mermaid
flowchart LR
  S3[Object uploaded]:::client -->|"event"| F1[Function: make thumbnail]:::service
  API[HTTP request]:::client -->|"API gateway"| F2[Function: create order]:::service
  F2 -->|"put item, conditional on id"| DB[(Managed DB)]:::data
  F2 -->|"message"| Q[[Queue]]:::infra
  Q -->|"batch of 10"| F3[Function: send emails]:::service
  F3 -.->|"error: automatic retry"| Q
  Q -.->|"after N failures"| DLQ[[Dead-letter queue + alarm]]:::risk
  F1 -->|"write"| OS[(Object storage)]:::data
  F1 -.->|"writes to the same bucket<br/>that triggers it"| Loop[Infinite loop and bill]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Functions react to events and are retried automatically on failure, so every handler must be idempotent, every queue needs a dead-letter queue, and outputs must never re-trigger the same function.*

- **Retries are automatic** for asynchronous events: handlers must be idempotent (dedupe on the event or message id, conditional writes) ([3.5](../../03-backend-services/05-queues-and-background-jobs/README.md)).
- **Partial batch failures**: report which messages in a batch failed so successful ones are not retried.
- **Recursion**: a function writing to the bucket or topic that triggers it loops and bills you. Use separate prefixes or buckets, and recursion detection where the platform offers it.
- **Timeouts and limits**: maximum duration (15 minutes on Lambda), payload size and memory. Long work belongs in a queue-driven worker or a workflow engine (Step Functions, Temporal, Cloud Workflows).

### Cold starts, concurrency and connections

- **Cold starts**: a new instance loads the runtime and your code, adding from tens of milliseconds to seconds. Reduce with small packages, lazy imports, faster runtimes, and features such as provisioned concurrency, minimum instances or snapshot-based start where offered.
- **Concurrency**: each function instance usually handles one request at a time (Lambda), so a burst creates many instances. Set reserved concurrency limits to protect downstream systems.
- **Database connections**: a thousand instances opening connections exhausts PostgreSQL. Use a pooler (RDS Proxy, PgBouncer, Supabase or Neon poolers) or a database with an HTTP API.
- **State**: nothing survives between invocations reliably; keep state in managed stores.

### Cost: where the curve crosses

Pay-per-use is cheap at low and spiky traffic and expensive at high, steady traffic. Estimate monthly cost at today's load and at ten times: invocations, GB-seconds, API gateway requests, data transfer and logs. Steady, high-throughput services are often cheaper on serverless containers with minimum instances, or on reserved capacity. Watch for hidden costs: per-request API gateway fees, NAT gateways for functions in a VPC, and log ingestion ([12.6](../../12-operations/06-cost-and-finops/README.md)).

### Lock-in, honestly

Functions tie you to a provider's event formats, IAM and deploy tooling. Containers on Cloud Run, App Runner or Container Apps move easily. Keep business logic in plain modules with thin handlers, and use infrastructure as code (Terraform, AWS SAM, SST, Serverless Framework) so environments are reproducible ([10.3](../03-infrastructure-as-code/README.md)).

## In practice

An idempotent SQS-triggered Lambda handler with partial batch failure reporting (Python):

```python
import json, os, boto3
from botocore.exceptions import ClientError

table = boto3.resource("dynamodb").Table(os.environ["PROCESSED_TABLE"])

def handler(event, context):
    failures = []
    for record in event["Records"]:
        msg_id = record["messageId"]
        try:
            table.put_item(Item={"id": msg_id}, ConditionExpression="attribute_not_exists(id)")
        except ClientError as e:
            if e.response["Error"]["Code"] == "ConditionalCheckFailedException":
                continue                                  # already processed: skip
            failures.append({"itemIdentifier": msg_id}); continue
        try:
            send_receipt(json.loads(record["body"]))      # your side effect, with its own idempotency key
        except Exception:
            table.delete_item(Key={"id": msg_id})         # allow a retry
            failures.append({"itemIdentifier": msg_id})
    return {"batchItemFailures": failures}               # requires ReportBatchItemFailures on the trigger
```

## Production checklist

- [ ] The platform choice is recorded with expected cost at current and 10x load.
- [ ] Every asynchronous handler is idempotent, reports partial batch failures, and has a dead-letter queue with an alarm.
- [ ] Concurrency limits protect databases and third-party APIs; connections go through a pooler.
- [ ] Cold starts are measured at p99 and addressed where they matter.
- [ ] Triggers cannot recurse; long work runs in queues or workflows.
- [ ] Functions have least-privilege roles and are deployed with infrastructure as code.

## Common mistakes

- **Non-idempotent handlers.** Automatic retries send the email or charge the card twice.
- **Unlimited concurrency against PostgreSQL.** A traffic spike becomes a database outage.
- **Recursive triggers.** A function writing to its own trigger bucket runs up a large bill overnight.
- **Serverless for heavy, steady load.** Per-request pricing loses to reserved or container capacity.
- **Business logic inside handlers.** Testing is hard and moving platforms means a rewrite.

## Summary

- PaaS and serverless containers fit most web apps; functions fit events and glue; edge functions fit latency-critical small tasks.
- Assume retries: idempotent handlers, partial batch reporting, dead-letter queues.
- Manage cold starts, concurrency limits and database connections deliberately.
- Model cost at scale, keep handlers thin, and deploy everything as code.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Sheen Brisals and Luke Hedger, *Serverless Development on AWS* (O'Reilly, 2024).
- AWS, [Lambda best practices](https://docs.aws.amazon.com/lambda/latest/dg/best-practices.html) and [Handling errors with SQS batches](https://docs.aws.amazon.com/lambda/latest/dg/services-sqs-errorhandling.html).
- Google Cloud, [Cloud Run documentation](https://cloud.google.com/run/docs).

### Watch

- [AWS Lambda under the hood](https://www.infoq.com/articles/aws-lambda-under-the-hood/) (QCon talk, written up on InfoQ): how Firecracker micro-VMs, placement and caching make functions start fast.

### Reference

- [Serverless Land patterns](https://serverlessland.com/patterns), [SST](https://sst.dev/), [AWS SAM](https://docs.aws.amazon.com/serverless-application-model/).
