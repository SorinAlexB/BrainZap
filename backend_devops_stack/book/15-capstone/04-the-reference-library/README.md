# 15.4 The reference library

> Track: **Core** · Time: ~20 min · Prerequisites: none
>
> You will be able to: pick the next book, course or documentation to study for any area of backend and DevOps work, and judge whether a new resource is worth your time.

## Why this matters

This book is a fast track; depth comes from a small number of excellent sources. There are thousands of courses and books on these topics, most of them mediocre or out of date. This chapter is the curated short list: for each area, the one resource to read first, and what to read next. Editions and years are given so you get the right one (as of December 2026).

## The essentials

### If you read only five books

1. Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd ed. (O'Reilly, 2026). Data systems, replication, partitioning, transactions, streams: the foundation of backend engineering.
2. Betsy Beyer, Chris Jones, Jennifer Petoff and Niall Richard Murphy (eds.), [*Site Reliability Engineering*](https://sre.google/sre-book/table-of-contents/) (O'Reilly, 2016), free online, with its companion [*The Site Reliability Workbook*](https://sre.google/workbook/table-of-contents/) (2018).
3. Michael T. Nygard, *Release It!*, 2nd ed. (Pragmatic Bookshelf, 2018). Stability patterns and anti-patterns from real outages.
4. Sam Newman, *Building Microservices*, 2nd ed. (O'Reilly, 2021).
5. Nicole Forsgren, Jez Humble and Gene Kim, *Accelerate* (IT Revolution, 2018), or Jez Humble and David Farley, *Continuous Delivery* (Addison-Wesley, 2010) if you want the practice rather than the research.

### By area

| Area | Start with | Then |
| --- | --- | --- |
| Networking and HTTP | Ilya Grigorik, [*High Performance Browser Networking*](https://hpbn.co/) (2013, free) | Kurose and Ross, *Computer Networking: A Top-Down Approach*, 8th ed. (2020) |
| Linux and performance | William Shotts, [*The Linux Command Line*](https://linuxcommand.org/tlcl.php) (free) | Brian Ward, *How Linux Works*, 3rd ed. (2021); Brendan Gregg, *Systems Performance*, 2nd ed. (2020) |
| API design | JJ Geewax, *API Design Patterns* (2021) | Google [AIPs](https://google.aip.dev/); [Zalando guidelines](https://opensource.zalando.com/restful-api-guidelines/) |
| Databases | Markus Winand, [*Use The Index, Luke*](https://use-the-index-luke.com/) (free) | Alex Petrov, *Database Internals* (2019); Egor Rogov, [*PostgreSQL 14 Internals*](https://postgrespro.com/community/books/internals) (free) |
| Messaging and events | Jay Kreps, [The Log](https://engineering.linkedin.com/distributed-systems/log-what-every-software-engineer-should-know-about-real-time-datas-unifying) (2013) | Hohpe and Woolf, *Enterprise Integration Patterns* (2003); *Kafka: The Definitive Guide*, 2nd ed. (2021) |
| Testing | Vladimir Khorikov, *Unit Testing Principles, Practices, and Patterns* (2020) | [*Software Engineering at Google*](https://abseil.io/resources/swe-book) (2020, free), testing chapters |
| Security | [OWASP Top 10:2025](https://owasp.org/Top10/2025/) and [Cheat Sheet Series](https://cheatsheetseries.owasp.org/) | Andrew Hoffman, *Web Application Security*, 2nd ed. (2024); PortSwigger [Web Security Academy](https://portswigger.net/web-security) (free labs) |
| Auth | Aaron Parecki, [OAuth 2.0 Simplified](https://www.oauth.com/) | Richer and Sanso, *OAuth 2 in Action* (2017) |
| Microservices and DDD | Sam Newman, *Building Microservices*, 2nd ed. (2021) | Vlad Khononov, *Learning Domain-Driven Design* (2021); Chris Richardson, *Microservices Patterns* (2018); Skelton and Pais, *Team Topologies* (2019) |
| Distributed systems theory | Martin Kleppmann's [Cambridge lecture series](https://www.cl.cam.ac.uk/teaching/2122/ConcDisSys/materials.html) (free videos and notes) | [MIT 6.5840](https://pdos.csail.mit.edu/6.824/) (lectures and labs); [Jepsen analyses](https://jepsen.io/analyses) |
| Containers | Docker [docs](https://docs.docker.com/) | Liz Rice, *Container Security* (2020) |
| Kubernetes | Burns, Beda, Hightower and Evenson, *Kubernetes: Up and Running*, 3rd ed. (2022) | Rosso et al., *Production Kubernetes* (2021); Ibryam and Huß, *Kubernetes Patterns*, 2nd ed. (2023); [Kubernetes The Hard Way](https://github.com/kelseyhightower/kubernetes-the-hard-way) |
| Infrastructure as code | Yevgeniy Brikman, *Terraform: Up & Running*, 3rd ed. (2022) | Kief Morris, *Infrastructure as Code*, 3rd ed. (2025) |
| CI/CD and DevOps culture | Humble and Farley, *Continuous Delivery* (2010) | *Accelerate* (2018); [dora.dev](https://dora.dev/); Kim, Behr and Spafford, *The Phoenix Project* (2013) |
| Observability | Majors, Fong-Jones and Miranda, *Observability Engineering*, 2nd ed. | [OpenTelemetry docs](https://opentelemetry.io/docs/); [Prometheus docs](https://prometheus.io/docs/) |
| SLOs and on-call | SRE book chapters 4 and 6; Workbook chapters 2 and 5 | Alex Hidalgo, *Implementing Service Level Objectives* (2020) |
| Incidents | [PagerDuty Incident Response](https://response.pagerduty.com/) | Richard Cook, [How Complex Systems Fail](https://how.complexsystems.fail/); Rosenthal and Jones, *Chaos Engineering* (2020) |
| Architecture | Richards and Ford, *Fundamentals of Software Architecture*, 2nd ed. (2025) | Ford, Richards, Sadalage and Dehghani, *Software Architecture: The Hard Parts* (2021) |
| Cloud | Your provider's Well-Architected framework | [Amazon Builders' Library](https://aws.amazon.com/builders-library/) |
| Cost | Storment and Fuller, *Cloud FinOps*, 2nd ed. (2023) | [FinOps Framework](https://www.finops.org/framework/) |
| System design | ML/AI stack [Part 15](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design) | Alex Xu, *System Design Interview*, vols 1 and 2; [System Design Primer](https://github.com/donnemartin/system-design-primer) |

### Videos and courses worth your time

- MIT, [The Missing Semester](https://missing.csail.mit.edu/): shell, git, tooling.
- Martin Kleppmann, [Distributed Systems](https://www.cl.cam.ac.uk/teaching/2122/ConcDisSys/materials.html) (Cambridge): about eight hours of lectures that cover the theory most engineers lack.
- MIT 6.5840, [Distributed Systems](https://pdos.csail.mit.edu/6.824/): lectures plus the best labs available (build Raft yourself).
- CMU Database Group, [YouTube](https://www.youtube.com/@CMUDatabaseGroup): full database systems courses.
- Josh Evans, [Mastering Chaos: A Netflix Guide to Microservices](https://www.infoq.com/presentations/netflix-chaos-MicroServices/) (QCon 2016).
- Gil Tene, [How NOT to Measure Latency](https://qconsf.com/sf2015/presentation/how-not-measure-latency.html) (QCon 2015).
- Rob Pike, [Concurrency is not Parallelism](https://go.dev/blog/waza-talk) (2012).
- Google, [The Art of SLOs](https://sre.google/resources/practices-and-processes/art-of-slos/) workshop.
- Channels: [Hussein Nasser](https://www.youtube.com/@hnasr) (backend protocols in depth), [ByteByteGo](https://www.youtube.com/@ByteByteGo) (system design explainers), [TechWorld with Nana](https://www.youtube.com/@TechWorldwithNana) (Docker, Kubernetes, DevOps tooling for beginners), [Dave Farley's Continuous Delivery](https://www.youtube.com/@ContinuousDelivery), [CNCF](https://www.youtube.com/@cncf) (all KubeCon talks), [GOTO Conferences](https://www.youtube.com/@GOTO-).

### Newsletters and blogs that stay good

- [Amazon Builders' Library](https://aws.amazon.com/builders-library/) and the engineering blogs of companies operating at scale (Cloudflare, Stripe, Netflix, Shopify, Discord).
- [Martin Fowler's site](https://martinfowler.com/): architecture and delivery articles, many referenced in this book.
- [Brendan Gregg's site](https://www.brendangregg.com/): performance.
- [Julia Evans](https://jvns.ca/) and [wizardzines](https://wizardzines.com/): networking and Linux, explained clearly.

### Judging a new resource

```mermaid
flowchart TD
  R[New book, course or article]:::note --> A{"Author built or ran<br/>such systems?"}
  A -->|"no"| Skip[Skim or skip]:::risk
  A -->|"yes"| D{"Current for the tool<br/>and version you use?"}
  D -->|"no"| Prim[Look for a primary source:<br/>spec, paper, official docs]:::service
  D -->|"yes"| T{"Covers trade-offs and<br/>failure modes, agrees with docs?"}
  T -->|"no"| Prim
  T -->|"yes"| Inv[Invest the hours]:::service
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*A minute of checking author, date and depth saves hours on resources that are outdated or only show the happy path.*

Before investing hours, check: Is the author someone who built or ran such systems? Is it current for fast-moving tools (check the date and version)? Does it explain trade-offs and failure modes, or only the happy path? Does it agree with the official documentation? Is there a free primary source (spec, paper, docs) that covers the same ground better?

## Production checklist

- [ ] For each area you work in, you have picked one "start with" resource and scheduled time to finish it.
- [ ] You follow the official documentation and release notes of the tools you run in production.
- [ ] You keep notes or flashcards of what you learn, and review them.

## Common mistakes

- **Starting many courses, finishing none.** Pick one per area and finish it.
- **Video only.** Watching feels productive; doing the labs and exercises is what builds skill.
- **Outdated tutorials.** Check dates and versions, especially for Kubernetes, CI and cloud tooling.
- **Skipping the classics.** Many of the best resources (Release It!, the SRE book, DDIA) age slowly because ideas age slowly.

## Summary

- Five books cover most of the field: DDIA, the SRE books, Release It!, Building Microservices, and Accelerate or Continuous Delivery.
- For each area, one "start with" resource and one or two "then" resources.
- Free, high-quality sources exist for almost everything: the SRE books, HPBN, Use The Index Luke, Kleppmann's and MIT's lectures, OWASP.
- Judge new resources by author experience, recency, trade-off coverage and agreement with official docs.
- Finish what you start, and practise.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Start with the first of the five books above that covers your weakest area.

### Watch

- Kleppmann's Cambridge lecture series, if you watch only one course.

### Reference

- The *Go deeper* section of each chapter in this book.
