# 15.3 Final assignment: build the orders SaaS

> Track: **Core** · Time: ~20 min to read, several weeks to build · Prerequisites: [15.1 The production readiness review](../01-production-readiness-review/README.md) and the Core chapters of your roadmap
>
> You will be able to: plan and build a small but real multi-tenant SaaS end to end, from the first endpoint to a monitored, secured, continuously deployed system, and prove each milestone with automated checks.

## Why this matters

Each chapter practised one idea in isolation. Production work is the combination: the cache that changes your consistency story, the pipeline that must sign what the cluster verifies, the billing webhook that needs the idempotent job queue. The final assignment is the orders SaaS that runs through the whole cookbook, built by you, on your own machine or a virtual machine you control, one milestone at a time. When you finish, you have a portfolio project and the experience of having run the full production checklist yourself.

## The essentials

### What you build

A multi-tenant orders service for small shops: organisations sign up, invite teammates with roles, create products and orders, take payments through a billing provider's test mode, and receive email notifications. It has a REST API with an OpenAPI contract, a small web front end, Postgres, a cache, a queue with workers, object storage for invoices, and full observability.

```mermaid
flowchart LR
  subgraph Edge[Edge]
    Web[Web app]:::client
    CDN[CDN or static hosting]:::infra
  end
  subgraph Platform[Kubernetes or Compose on your VM]
    API[orders-api]:::service
    Worker[workers: emails,<br/>invoices, webhooks]:::service
    Cache[(Redis)]:::data
    Q[(Queue)]:::data
    DB[(Postgres with<br/>row-level security)]:::data
    S3[(Object storage)]:::data
    Obs[OpenTelemetry,<br/>Prometheus, Grafana]:::infra
  end
  Pay[Billing provider<br/>test mode]:::note
  Mail[Email provider<br/>sandbox]:::note
  Web -->|"HTTPS, OIDC login"| API
  CDN -->|"static assets"| Web
  API -->|"reads"| Cache
  API -->|"SQL, tenant scoped"| DB
  API -->|"enqueue"| Q
  Q -->|"consume"| Worker
  Worker -->|"PDF invoices"| S3
  Worker -->|"send"| Mail
  Pay -->|"signed webhooks"| API
  API -.->|"traces, metrics, logs"| Obs
  Worker -.->|"traces, metrics, logs"| Obs
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The target system: one API and one worker type over Postgres, a cache, a queue and object storage, with external billing and email in test mode, all observable.*

Choose any language from [14.4](../../14-specialisations/04-language-tracks/README.md). Use free or local tools only: Docker Compose or kind, MinIO for object storage, provider test modes and email sandboxes.

### Milestones

Each milestone ends with checks that a script in your repository runs (`make verify-mN` or similar), plus the relevant chapter's production checklist.

| # | Milestone | Proven by | Chapters |
| --- | --- | --- | --- |
| 1 | **Service skeleton**: health and readiness, config from env, structured logs, graceful shutdown | Probes return 200 and 503 correctly; SIGTERM drains in-flight requests | 3.1, 1.6 |
| 2 | **API and data**: products and orders CRUD with an OpenAPI contract, migrations, pagination, idempotency keys | Contract tests pass; a repeated POST with the same key creates one order | 3.2, 4.1 to 4.3, 4.6 |
| 3 | **Accounts and tenants**: signup, organisations, invitations, roles, tenant isolation | A test proves tenant A can never read tenant B, at the API and with row-level security | 6.2, 13.1, 13.2 |
| 4 | **Async work**: queue, workers, retries with back-off, dead-letter queue, invoice PDFs in object storage, emails | Killing a worker mid-job loses no work and sends no duplicate email | 3.5, 3.6, 13.5 |
| 5 | **Delivery**: multi-stage image, CI with tests and scans, SBOM, signed images, deploy by digest | A pull request runs the pipeline; an unsigned image is rejected | 9.1 to 9.6, 6.6, 6.7 |
| 6 | **Run it**: Kubernetes (or Compose) with probes, resources, autoscaling, secrets, network policies | `kubectl drain` on a node keeps the API serving; pods run as non-root | 11.1 to 11.5 |
| 7 | **Observe it**: traces, RED metrics, SLOs with burn-rate alerts, a dashboard and a runbook | A load test at target traffic meets the SLO; a fault you inject pages within minutes | 12.1 to 12.4 |
| 8 | **SaaS features**: billing with test-mode webhooks, entitlements, feature flags, rate limits per tenant | Duplicate and out-of-order webhooks leave correct state; a free tenant hits its limit | 13.3, 13.4, 6.9 |
| 9 | **Prove it**: backups with a timed restore, a threat model, a security scan, the production readiness review | A restore drill meets your RTO; the PRR has no open high-risk items | 12.5, 6.4, 15.1 |

### Rules of the assignment

- **Small vertical slices.** Each milestone is deployable; never leave the main branch broken.
- **Everything as code**: infrastructure, dashboards, alerts and policies live in the repository.
- **Write it down**: an ADR for each significant decision ([7.10](../../07-architecture/10-documenting-architecture/README.md)) and a short postmortem for anything that broke.
- **Use the tutor as a reviewer**, not an author: paste a design or a diff and ask for a senior engineer's review.

### Where to run it

Work on your own computer or a virtual machine you control (a local VM with Multipass, Vagrant or UTM, or a small cloud VM). Keep secrets in a local `.env` or a secrets manager, never in the repository. If you use a cloud VM, restrict SSH to your IP and use key-based login only; never paste a private key into a web form or a hosted service.

## In practice

A verification target for milestone 2, so progress is checked by a script and not by memory:

```make
verify-m2:
	docker compose up -d --wait
	npx @stoplight/prism-cli proxy openapi.yaml http://localhost:8080 --errors &  # validates every response against the contract
	sleep 2
	./scripts/contract-tests.sh http://localhost:4010
	# idempotency: the same key twice creates one order
	k=$$(uuidgen); for i in 1 2; do \
	  curl -sf -X POST localhost:8080/v1/orders -H "Idempotency-Key: $$k" -H "Authorization: Bearer $$TOKEN" -d @fixtures/order.json; done
	test "$$(psql -tAc "select count(*) from orders where idempotency_key='$$k'")" = "1"
```

## Production checklist

- [ ] Every milestone has an automated verification target that passes in CI.
- [ ] The production readiness review (15.1) has been run on the finished system.
- [ ] Tenant isolation, idempotency and restore are proven by tests, not assumed.
- [ ] Load test results, SLO dashboards and the threat model are in the repository.
- [ ] A README lets a stranger run the whole system locally in under 15 minutes.

## Common mistakes

- **Building everything before deploying anything.** Deploy milestone 1 first; delivery problems surface early.
- **Skipping tests for the boring parts.** Tenant isolation and webhooks are exactly where bugs hide.
- **Over-scoping.** Two order states and one product type are enough; depth beats breadth.
- **Real payment or customer data.** Use test modes and synthetic data only.

## Summary

- Build the orders SaaS end to end in nine milestones, each proven by automated checks.
- Work on your own machine or VM with free and local tools, and keep secrets out of the repository.
- Finish with the production readiness review; the result is a portfolio project and real production experience.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Jez Humble and David Farley, *Continuous Delivery* (Addison-Wesley, 2010).
- Google, [*The Site Reliability Workbook*](https://sre.google/workbook/table-of-contents/), for SLOs, alerting and launch checklists.

### Watch

- Gil Tene, [How NOT to measure latency](https://www.infoq.com/presentations/latency-response-time) (QCon San Francisco 2015), before you run the milestone 7 load test.

### Reference

- [Docker Compose](https://docs.docker.com/compose/), [kind](https://kind.sigs.k8s.io/), [MinIO](https://min.io/docs/minio/linux/index.html), [Stripe test mode](https://docs.stripe.com/testing), [Prism](https://stoplight.io/open-source/prism).
