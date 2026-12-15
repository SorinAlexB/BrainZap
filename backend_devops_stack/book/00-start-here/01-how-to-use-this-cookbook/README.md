# 0.1 How to use this cookbook

> Track: **Core** · Time: ~15 min · Prerequisites: none
>
> You will be able to: plan a route through the book, set up a practice environment, and use the quizzes, exercises and references the way they are meant to be used.

## Why this matters

Backend and DevOps is a wide field. Roadmaps list hundreds of tools, and it is easy to spend months on tutorials for tools you will never use while missing the ideas that cause real outages: timeouts, idempotency, connection limits, migrations, alerting. This book is a fast track through those ideas. It is deliberately short, and it is honest about where the depth lives: in a small number of excellent books, talks and official docs that each chapter names.

## The essentials

**Core and Deep.** Core chapters (35 of them) are the fast track: read them in order. Deep chapters cover things most services need later, or only some services need. No Core chapter depends on a Deep one.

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

# A local Kubernetes cluster for Part 12 (kind runs Kubernetes inside Docker)
kind create cluster --name practice
kubectl get nodes

# Command-line HTTP and load tools used in the exercises
curl --version
```

A cloud free tier is useful for Part 12, but never required: every exercise has a local variant. If you do use a cloud account, set a budget alert on day one (chapter 13.6 explains why and how).

## Production checklist

- [ ] I know which chapters are Core and which are Deep.
- [ ] I have a container runtime and a local Kubernetes cluster that start.
- [ ] I have picked a language and framework for the orders service.
- [ ] I have a place to keep my quiz misses and review them a few days later.

## Common mistakes

- **Collecting tools instead of ideas.** Knowing five CI products is less useful than knowing why a pipeline must be fast and reproducible. Learn the idea, then one tool well.
- **Reading without doing.** You will not understand retries until you have watched a retry storm in a load test. Do the exercises.
- **Skipping the boring parts.** Backups, migrations and alerting look dull until the day they decide whether you lose data.
- **Following stale tutorials.** Tooling moves fast. When a tutorial and the official docs disagree, the docs win.

## Summary

- Read the 35 Core chapters in order; use Deep chapters when you need them.
- Each chapter: essentials, a production checklist, common mistakes, and curated references.
- Retrieve before you re-read: answer the quiz from memory.
- Build the orders service as you go; every part adds one production concern.
- Go deeper with one well-chosen book, talk or doc per part.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- roadmap.sh, [Backend Developer Roadmap](https://roadmap.sh/backend) and [DevOps Roadmap](https://roadmap.sh/devops). Useful as a map of what exists; this book tells you what to learn first.
- Kamran Ahmed et al., [Developer Roadmaps on GitHub](https://github.com/kamranahmedse/developer-roadmap), the source of those maps.

### Watch

- MIT, [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): short lectures on the shell, editors, git, debugging and tooling. The best free preparation for this book.

### Reference

- Docker, [Get started](https://docs.docker.com/get-started/).
- Kubernetes SIGs, [kind: Quick Start](https://kind.sigs.k8s.io/docs/user/quick-start/).
