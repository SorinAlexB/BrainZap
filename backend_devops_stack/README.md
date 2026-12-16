# Full-Stack Production Cookbook

One fast-track cookbook for four career roadmaps: **Backend**, **DevOps**, **Software Architect** and **DevSecOps**. It covers what it takes to build, ship, secure and operate production apps and SaaS products: programming craft and design patterns, backend services and APIs, data, a little frontend, security and DevSecOps, architecture and system design, containers and CI/CD, cloud and infrastructure as code, Kubernetes, operations and SRE, and the SaaS layer.

Every chapter is short (10 to 20 minutes for a Core chapter). It teaches the ideas that matter on a real system, gives you copyable recipes and a production checklist, and then points you to the best books, talks and official docs to go deeper.

## Who it is for

You can program in one language (any of Python, Go, Java, TypeScript, C#) and you want to work as a backend, DevOps, platform or security engineer, or grow into an architect. No prior operations experience is needed.

## How the cookbook is organised

```mermaid
flowchart TB
  S[0 Start here]:::note --> F[1 Foundations]:::service
  F --> C[2 Programming craft]:::service
  F --> D[9 Delivery: containers and CI/CD]:::infra
  C --> B[3 Backend services]:::service
  B --> DA[(4 Data)]:::data
  B --> FE[5 Frontend and full stack]:::client
  B --> SEC[6 Security and DevSecOps]:::risk
  DA --> A[7 Architecture]:::service
  A --> SD[8 System design]:::service
  D --> CL[10 Cloud and infrastructure]:::infra
  CL --> K[11 Kubernetes]:::infra
  K --> O[12 Operations and SRE]:::infra
  SEC -->|"secures"| D
  SD --> SaaS[13 SaaS]:::service
  O --> SP[14 Specialisations]:::note
  SaaS --> CAP[15 Capstone]:::note
  SP --> CAP
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Building blocks on the left feed architecture and system design; delivery, cloud, Kubernetes and operations run down the right; security secures the delivery path; everything meets in the capstone.*

| Part | What you learn | Roadmaps |
| --- | --- | --- |
| [0 Start here](book/00-start-here/README.md) | How to use the cookbook, what "production-ready" means, the game | all |
| [1 Foundations](book/01-foundations/README.md) | The web and networks, Linux, scripting, Git, concurrency, language choice | Backend, DevOps, DevSecOps |
| [2 Programming craft](book/02-programming-craft/README.md) | Clean code, design principles and patterns, errors, testing | Backend, Architect |
| [3 Backend services](book/03-backend-services/README.md) | Service anatomy, APIs, caching, queues, files, real time | Backend |
| [4 Data](book/04-data/README.md) | SQL, PostgreSQL, datastores, scaling, transactions, CDC, analytics | Backend, Architect |
| [5 Frontend and full stack](book/05-frontend-and-full-stack/README.md) | Frontend essentials, API contracts, rendering and web performance | Backend |
| [6 Security and DevSecOps](book/06-security/README.md) | OWASP, auth, threat modelling, secrets, SAST, supply chain, vulnerability management | DevSecOps, Backend, Architect |
| [7 Architecture](book/07-architecture/README.md) | Trade-offs, styles, DDD, communication, consistency, resilience, ADRs, leadership | Architect, Backend |
| [8 System design](book/08-system-design/README.md) | A method, scaling, case studies, AI features | Backend, Architect |
| [9 Delivery](book/09-delivery/README.md) | Docker, Compose, GitHub Actions, GitLab CI, Jenkins, deployment strategies, pipeline security | DevOps, DevSecOps |
| [10 Cloud and infrastructure](book/10-cloud-and-infrastructure/README.md) | Cloud, serverless, Terraform, configuration management, policy as code, landing zones | DevOps, DevSecOps, Architect |
| [11 Kubernetes](book/11-kubernetes/README.md) | Core objects, networking, Helm and GitOps, operations, security | DevOps, DevSecOps |
| [12 Operations and SRE](book/12-operations/README.md) | Observability, SLOs, incidents, performance, backups, cost | DevOps, Backend |
| [13 SaaS](book/13-saas/README.md) | Tenancy, organisations and roles, billing, flags, notifications | Backend, Architect |
| [14 Specialisations](book/14-specialisations/README.md) | One chapter per specialised role on the four roadmaps | all |
| [15 Capstone](book/15-capstone/README.md) | Readiness review, design practice, final project, reference library | all |

## How to study

1. Pick your roadmap in the reader (`/roadmaps`) and follow its links, or read the Core chapters of the parts listed for it above.
2. Read a chapter with its *Production checklist* open next to a service you know.
3. Answer its `quiz.yaml` from memory, then do at least the first exercise.
4. Pick one *Go deeper* item per part and actually finish it. The chapters are a map; the books and courses are the territory.

The companion project runs through every part: a small "orders" service that you build, secure, ship, deploy and operate, ending with a production readiness review in Part 15.

## Related

The [ML/AI stack](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack) in this repository covers the AI Engineer, Machine Learning and MLOps roadmaps, and goes deeper on data systems in its Part 15.

## Contributing

The writing standard is [CONTRIBUTING.md](CONTRIBUTING.md). Run `python tools/build_part_readmes.py` after changing the outline, and `python tools/check_book.py` from this folder before you finish a change.
