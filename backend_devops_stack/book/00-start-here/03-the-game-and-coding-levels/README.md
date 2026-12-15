# 0.3 The game and the coding levels

> Track: **Core** · Time: ~10 min · Prerequisites: [0.2 What production-ready means](../02-what-production-ready-means/README.md)
>
> You will be able to: use each chapter's Play tab, explain how Build the System scores a design, and plan how the levels, the quizzes and the final assignment fit into your study routine.

## Why this matters

Reading about a rate limiter and writing one are different skills. Research on learning (summarised well in *Make It Stick*) shows that retrieving and applying an idea fixes it in memory far better than re-reading it. So every chapter of this cookbook ends with something to do, not just something to read: a short coding or config challenge, or a system to design under realistic load. The levels are small on purpose, usually 10 to 20 minutes, so they fit right after the chapter while the idea is fresh.

## The essentials

### How a chapter works

```mermaid
flowchart LR
  Read[Lesson:<br/>read the chapter]:::service -->|"recall"| Quiz[Self-check:<br/>quiz and flashcards]:::service
  Quiz -->|"apply"| Play[Play tab:<br/>code, config or system level]:::infra
  Play -->|"tests or stars pass"| Done[Level complete,<br/>progress saved]:::data
  Play -.->|"stuck"| Hint[Hints, then the tutor,<br/>then the reference]:::note
  Hint -->|"try again"| Play
  Done -->|"every part"| Final[Final assignment:<br/>build the orders SaaS]:::client
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Read, recall, apply; when stuck, take one hint at a time before looking at the reference, and finish with the final assignment.*

### Three kinds of level

| Kind | You do | It checks |
| --- | --- | --- |
| **Coding challenge** | Write JavaScript for the chapter's idea: an LRU cache, a token bucket, retries with back-off, a circuit breaker | Tests run in a sandbox in your browser, with no network and a 4 second limit |
| **Config challenge** | Write a real file: a Dockerfile, a Kubernetes manifest, a migration, a CI workflow, a Terraform module | Named rules, such as "runs as a non-root user" or "has a readiness probe" |
| **Build the System** | Design an architecture from load balancers, app servers, caches, databases, queues, workers and CDNs | A simulator runs normal traffic and failure events, then awards up to three stars |

JavaScript is used for coding levels because it runs safely in every browser; the ideas carry to any language ([14.4](../../14-specialisations/04-language-tracks/README.md)). Time-based levels give you a `clock` with `clock.now()`, so tests can fast-forward time instead of waiting.

### How Build the System scores you

The simulator uses deliberately simple, honest maths so you can check every number yourself:

- Each component has a capacity per instance (for example about 500 requests per second for a medium app server and 2,500 for a database node) and a monthly cost.
- **Utilisation** u = load / capacity of the instances still running. Latency of a component is its base latency divided by (1 - u), a single-queue approximation: at 50 percent load latency doubles, at 90 percent it is ten times higher. At or above 100 percent the component drops the excess.
- Caches and CDNs absorb the share given by their hit rate. Read replicas add read capacity, but writes go only to the primary. A queue accepts writes quickly, and workers must keep up or the backlog grows.
- **p99** is estimated as three times the slowest path's mean latency.
- Events are run as separate phases: a traffic spike, a zone outage (instances are spread round-robin across the zones you choose; single-zone parts live in zone a), a cache flush, or a slow dependency.

Stars: one for meeting the latency and availability targets under normal traffic, one for surviving every event (availability met, p99 within twice the target), and one for staying within budget. Forty servers will pass the first two and lose the third, which is the point: production engineering is about trade-offs.

### Getting unstuck

1. Read the failing test or the debrief; it names the overloaded component or the broken rule.
2. Take hints one at a time.
3. Ask the study companion; its "hint, not the answer" button sends your attempt and the failing check.
4. Only then open the reference solution, and compare it with yours.

Progress (completed levels and best stars) stays in your browser, like your roadmap ticks.

## In practice

A warm-up: this chapter's own level asks you to write the two formulas the simulator uses. With them you can predict a Build the System result before pressing Run:

```javascript
// Three medium app servers (500 req/s each) receiving 1,200 req/s, base latency 20 ms
const u = 1200 / (3 * 500);       // 0.8
const latency = 20 / (1 - u);     // 100 ms at this tier
```

## Production checklist

- [ ] You finish each chapter's level right after reading it, while the idea is fresh.
- [ ] You take hints one at a time before opening the reference.
- [ ] For system levels, you can explain why each component is there and what it costs.
- [ ] You revisit failed quiz questions and levels a few days later.

## Common mistakes

- **Copying the reference straight away.** You learn the shape of an answer but not how to find it.
- **Over-building in Build the System.** Passing with a huge budget hides the real design question.
- **Skipping levels in Deep chapters you need for work.** They are where the details stick.

## Summary

- Every chapter has a level: coding, config or Build the System.
- Code runs in a browser sandbox; configs are checked by named rules; systems are simulated with simple queueing maths.
- Three stars mean targets met, failures survived and budget respected.
- The final assignment ([15.3](../../15-capstone/03-final-assignment/README.md)) brings everything together on your own machine.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Peter C. Brown, Henry L. Roediger III and Mark A. McDaniel, *Make It Stick: The Science of Successful Learning* (Harvard University Press, 2014).
- Mor Harchol-Balter, *Performance Modeling and Design of Computer Systems: Queueing Theory in Action* (Cambridge University Press, 2013).

### Watch

- Gil Tene, [How NOT to measure latency](https://www.infoq.com/presentations/latency-response-time) (QCon San Francisco 2015).

### Reference

- The level format, for contributors: [CONTRIBUTING.md](https://github.com/SorinAlexB/BrainZap/blob/main/backend_devops_stack/CONTRIBUTING.md#levels), section Levels.
