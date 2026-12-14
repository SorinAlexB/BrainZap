# Backend & DevOps Fast Track

A fast-track guide to building, shipping and operating backend services in production: HTTP and APIs, databases, caching and queues, security, microservices, containers, CI/CD, cloud, Kubernetes, observability, SLOs and incident response.

Each chapter is short. It teaches the ideas that matter on a real service, gives you a production checklist, and then points you to the best books, talks, courses and official docs to go deeper. Read the Core chapters in order and you have the map; follow the *Go deeper* links when a topic becomes your job.

## Who it is for

You can program in one language (any of Python, Go, Java, TypeScript, C#) and you want to work as a backend, platform or DevOps engineer, or you already do and want the gaps filled. No prior operations experience is needed.

## How the book is organised

```mermaid
flowchart LR
  A[0 Start here] --> B[1 Foundations]
  B --> C[2 Building services]
  C --> D[3 Security]
  C --> E[4 Microservices]
  D --> F[5 Delivery]
  E --> F
  F --> G[6 Infrastructure]
  G --> H[7 Operating in production]
  H --> I[8 Capstone]
```

| Part | What you learn |
| --- | --- |
| [0 Start here](book/00-start-here/README.md) | How to use the book, and what "production-ready" means |
| [1 Foundations](book/01-foundations/README.md) | DNS, TCP, TLS and HTTP; Linux for servers; concurrency and async I/O |
| [2 Building services](book/02-building-services/README.md) | Service anatomy, API design, gRPC and GraphQL, databases, caching, queues, testing |
| [3 Security](book/03-security/README.md) | Authentication and authorization, the OWASP Top 10, secrets and supply chain |
| [4 Microservices](book/04-microservices/README.md) | When to split, service boundaries, communication, resilience, data consistency |
| [5 Delivery](book/05-delivery/README.md) | Git workflows, containers, CI, CD and deployment strategies |
| [6 Infrastructure](book/06-infrastructure/README.md) | Cloud, infrastructure as code, Kubernetes, GitOps, load balancing |
| [7 Operating in production](book/07-operations/README.md) | Observability, SLOs, incidents, performance, backups, cost |
| [8 Capstone](book/08-capstone/README.md) | A production readiness review, system design practice, the reference library |

39 chapters: 35 Core (the fast track, about 20 hours of reading) and 4 Deep.

## How to study

1. Read a chapter. Keep the *Production checklist* open next to a service you know.
2. Answer its `quiz.yaml` from memory, then do at least the first exercise. Exercises are hands-on and run on your laptop or a free tier.
3. Pick one *Go deeper* item per part and actually finish it. The chapters are a map; the books and courses are the territory.

The book's companion project runs through every part: a small "orders" service that you build in Part 2, secure in Part 3, split in Part 4, ship in Part 5, deploy in Part 6 and operate in Part 7. Part 8 ends with a production readiness review of it.

## Related

The [ML/AI stack](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack) in this repository goes much deeper on data systems (replication, partitioning, transactions, stream processing) in its Part 15, built around Kleppmann's *Designing Data-Intensive Applications*.

## Contributing

The writing standard is [CONTRIBUTING.md](CONTRIBUTING.md). Run `python tools/check_book.py` from this folder before you finish a change.
