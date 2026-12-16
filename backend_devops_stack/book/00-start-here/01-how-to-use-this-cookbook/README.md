# 0.1 How to use this cookbook

> Track: **Core** · Time: ~15 min · Prerequisites: none
>
> You will be able to: pick the route through the cookbook for your roadmap (Backend, DevOps, Software Architect or DevSecOps), set up a practice environment, and use the quizzes, exercises and references the way they are meant to be used.

## Why this matters

Backend, DevOps, architecture and DevSecOps together form a wide field. Roadmaps list hundreds of tools, and it is easy to spend months on tutorials for tools you will never use while missing the ideas that cause real outages: timeouts, idempotency, connection limits, migrations, alerting. This cookbook is a fast track through those ideas, for four roadmaps at once. It is deliberately short, and it is honest about where the depth lives: in a small number of excellent books, talks and official docs that each chapter names.

## The essentials

**One cookbook, four roadmaps.** Topics that roadmaps share (Linux, Docker, threat modelling, architecture styles) are one chapter each, so you never read the same thing twice. The reader's Roadmaps page links every topic of each roadmap to its chapter. Without it, use the routes below.

```mermaid
flowchart LR
  P0[0 Start here]:::note --> P1[1 Foundations]:::service
  P1 --> BE[Backend: 2, 3, 4, 5, 6.1 to 6.5, 6.9, 7.3 to 7.8, 8, 9.1 to 9.5, 12.1 to 12.3, 13.1 and 13.2]:::client
  P1 --> DO[DevOps: 9, 10, 11, 12, plus 6.5]:::infra
  P1 --> AR[Architect: 2, 4, 7, 8, plus 6.4, 10.1 and 13.1]:::data
  P1 --> DS[DevSecOps: 6, 9, 10, 11, plus 12.1 and 12.3]:::risk
  BE --> SP[14 Specialisations, then 15 Capstone]:::note
  DO --> SP
  AR --> SP
  DS --> SP
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Everyone starts with Parts 0 and 1; each roadmap then reads the Core chapters of its own parts, and all four meet again in the specialisations and the capstone.*

**Core and Deep.** Core chapters are the fast track, 10 to 20 minutes each: read them in order within your route. Deep chapters cover what most systems need later, or only some need. No Core chapter depends on a Deep one.

**Every chapter has the same shape.**

| Section | What to do with it |
| --- | --- |
| Why this matters | Read it. If the situation is familiar, the chapter is for you right now. |
| The essentials | The ideas. Read carefully; this is what the quiz tests. |
| In practice | Configuration and commands to copy and adapt. |
| Production checklist | Keep it. Use it on real services and in code review. |
| Common mistakes | The failure modes you will meet. |
| Go deeper | Books (Read), talks and courses (Watch), official docs (Reference). Pick one. |

**Learn by retrieval, not re-reading.** After a chapter, answer `quiz.yaml` from memory before you look back. Getting things wrong and then seeing why is what makes them stick. The reader app also has a study companion that can quiz you one question at a time.

**Practise on something real.** The running example is a small "orders" service: an HTTP API that creates and lists orders, backed by PostgreSQL. You can write it in any language. Each part's exercises add a piece: an idempotent API, a cache, a queue, authentication, a container, a pipeline, a Kubernetes deployment, dashboards and alerts.

**Choosing references.** The *Go deeper* lists favour, in order: official documentation and specifications (always current), books that have stood the test of time, and talks by the people who built or ran the system. Editions and years are given so you can buy or borrow the right one.

## In practice

A practice environment that is enough for every exercise in this book:

```bash
# A container runtime: Docker Desktop, or Docker Engine / Podman on Linux
docker version

# A local Kubernetes cluster for Part 11 (kind runs Kubernetes inside Docker)
kind create cluster --name practice
kubectl get nodes

# Command-line HTTP and load tools used in the exercises
curl --version
```

A cloud free tier is useful for Parts 10 and 11, but never required: every exercise has a local variant. If you do use a cloud account, set a budget alert on day one (chapter 12.6 explains why and how).

## Production checklist

- [ ] I have picked my roadmap and know its Core chapters.
- [ ] I have a container runtime and a local Kubernetes cluster that start.
- [ ] I have picked a language and framework for the orders service.
- [ ] I have a place to keep my quiz misses and review them a few days later.

## Common mistakes

- **Collecting tools instead of ideas.** Knowing five CI products is less useful than knowing why a pipeline must be fast and reproducible. Learn the idea, then one tool well.
- **Reading without doing.** You will not understand retries until you have watched a retry storm in a load test. Do the exercises.
- **Skipping the boring parts.** Backups, migrations and alerting look dull until the day they decide whether you lose data.
- **Following stale tutorials.** Tooling moves fast. When a tutorial and the official docs disagree, the docs win.

## Summary

- Pick a roadmap and read its Core chapters in order; use Deep chapters when you need them.
- Each chapter: essentials, a production checklist, common mistakes, and curated references.
- Retrieve before you re-read: answer the quiz from memory.
- Build the orders service as you go; every part adds one production concern.
- Go deeper with one well-chosen book, talk or doc per part.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- roadmap.sh, [Backend Developer Roadmap](https://roadmap.sh/backend) and [DevOps Roadmap](https://roadmap.sh/devops). Useful as a map of what exists; this cookbook tells you what to learn first, and the reader's own roadmaps go further.
- Kamran Ahmed et al., [Developer Roadmaps on GitHub](https://github.com/kamranahmedse/developer-roadmap), the source of those maps.

### Watch

- MIT, [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): short lectures on the shell, editors, git, debugging and tooling. The best free preparation for this cookbook.

### Reference

- Docker, [Get started](https://docs.docker.com/get-started/).
- Kubernetes SIGs, [kind: Quick Start](https://kind.sigs.k8s.io/docs/user/quick-start/).
