# 14.2 Platform engineering: golden paths and developer portals

> Track: **Deep** · Time: ~35 min · Prerequisites: [11.3 Helm, Kubernetes in production and GitOps](../../11-kubernetes/03-kubernetes-in-production-and-gitops/README.md), [10.6 Well-architected reviews and landing zones](../../10-cloud-and-infrastructure/06-well-architected-and-landing-zones/README.md)
>
> You will be able to: treat an internal platform as a product with users, build a golden path from template to production, run a developer portal with a software catalogue, design platform APIs over Kubernetes and the cloud with operators and Crossplane, run security tooling as a shared platform, use Team Topologies to shape teams and their interactions, and measure whether the platform actually helps.

## Why this matters

As an organisation grows, every team rebuilds the same pipeline, Kubernetes manifests, dashboards and secrets setup, each slightly differently and each with its own security gaps. Platform engineers build the shared, self-service layer that makes the right way the easy way. The day-to-day mix is product work (talking to developer teams, prioritising), infrastructure and automation, and documentation. The classic failure is building a platform nobody asked for; the role is as much about adoption as technology.

## The essentials

### Platform as a product

From *Team Topologies* (Skelton and Pais): a platform team serves stream-aligned teams by reducing their cognitive load, offering capabilities "as a service" with clear interfaces. In practice:

- **Users and research**: interview teams, watch onboarding, measure time to first deploy.
- **Thinnest viable platform**: start with documentation and templates; add automation only where it pays.
- **Optional but attractive**: teams adopt because it is better, not because it is mandated; keep escape hatches.
- **Roadmap and support**: versioning, deprecations, office hours, a support channel and an SLO for the platform itself.

### Team Topologies in one page

*Team Topologies* gives the vocabulary most platform organisations use. It starts from **Conway's law**: a system's design ends up mirroring the communication structure of the organisation that builds it. So design the teams for the architecture you want (the "inverse Conway manoeuvre"), and limit each team's **cognitive load**, the amount it must understand to do its work. The authors separate intrinsic load (the problem itself), extraneous load (incidental complexity such as hand-built pipelines and obscure deploy steps) and germane load (learning the business domain); a platform exists to remove extraneous load so teams can spend their attention on the other two.

| Team type | Purpose | Example |
| --- | --- | --- |
| Stream-aligned | Delivers a flow of value for one product, domain or user journey, end to end | The orders team |
| Platform | Provides internal services that stream-aligned teams consume on their own | The team behind the golden paths and the portal |
| Enabling | Helps other teams adopt a skill or practice, then steps back | An SRE coaching group running SLO workshops |
| Complicated subsystem | Owns a part that needs deep specialist knowledge | Video encoding, a pricing engine, a search ranker |

Teams interact in three modes: **collaboration** (working closely for a limited time, for discovery), **X-as-a-service** (one consumes what the other provides through a clear interface, with little talking) and **facilitating** (one helps the other learn). A healthy platform starts in collaboration with a few teams to find out what they need, then moves to X-as-a-service as the capability stabilises. A platform that stays in collaboration with everyone has become a ticket queue, which is the bottleneck it was meant to remove.

### Golden paths

A golden path (or paved road) is an opinionated, supported way to build and run a common kind of service, end to end:

```mermaid
flowchart LR
  Dev[Developer]:::client -->|"choose template:<br/>REST service in Go"| Portal[Developer portal]:::service
  Portal -->|"scaffold repo with code,<br/>Dockerfile, pipeline, Helm chart"| Repo[New Git repo]:::service
  Portal -->|"register in catalogue:<br/>owner, system, docs"| Cat[(Software catalogue)]:::data
  Repo -->|"push triggers"| CI[Shared CI templates:<br/>tests, scans, SBOM, signing]:::infra
  CI -->|"image and manifests"| GitOps[GitOps repo]:::infra
  GitOps -->|"sync"| K8s[Kubernetes with policies,<br/>secrets, observability]:::infra
  K8s -->|"dashboards, SLOs, alerts"| Cat
  CI -.->|"policy violation"| Block[Blocked with a fix link]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*A golden path wires the template, catalogue, CI, GitOps and runtime together so a new service is production-ready on day one.*

The pieces, all covered earlier in the cookbook: templates, shared CI ([9.3](../../09-delivery/03-continuous-integration-with-github-actions/README.md), [9.6](../../09-delivery/06-pipeline-security/README.md)), infrastructure modules ([10.3](../../10-cloud-and-infrastructure/03-infrastructure-as-code/README.md)), GitOps ([11.3](../../11-kubernetes/03-kubernetes-in-production-and-gitops/README.md)), account vending ([10.6](../../10-cloud-and-infrastructure/06-well-architected-and-landing-zones/README.md)) and observability defaults ([12.1](../../12-operations/01-observability/README.md)).

### Platform APIs: abstractions over Kubernetes and the cloud

A golden path creates a service once; a **platform API** lets teams keep asking for infrastructure, self-service, through a stable interface. The question is where to draw the abstraction. Too low (raw Kubernetes manifests and cloud consoles) and every team carries the cognitive load; too high ("press deploy") and nobody can debug or tune anything. Most platforms offer a few high-level resources for the common cases (a service, a database, a queue, a bucket) and keep the lower layers reachable for the teams that need them.

The Kubernetes API is the usual way to build these resources, because it already provides authentication, RBAC, validation, an audit log and GitOps tooling:

- A **CustomResourceDefinition** (CRD) adds a new resource type, such as `Database`, with a schema.
- An **operator** is a controller that watches those resources and keeps reality matching them in a reconcile loop: create the database, set up backups, write the connection secret, report status ([14.6](../06-kubernetes-internals/README.md)). Writing one in Go with Kubebuilder or Operator SDK gives full control, at the cost of owning that code.
- **Crossplane** (a CNCF project) lets the platform team define such resources without writing a controller: a `CompositeResourceDefinition` declares the developer-facing API, and a `Composition` maps it to managed cloud resources (an RDS instance, a subnet group, an IAM role) through a pipeline of functions. Crossplane v2, released in 2025, made composite resources namespaced by default, so a team creates them directly in its own namespace. Other options in the same space include kro (Kube Resource Orchestrator) and Terraform or OpenTofu modules exposed through the portal with a CI pipeline behind them ([10.3](../../10-cloud-and-infrastructure/03-infrastructure-as-code/README.md)).

```mermaid
flowchart LR
  T[Team commits Database: size small<br/>to its GitOps folder]:::client -->|"Argo CD applies"| API[Kubernetes API: RBAC, schema validation]:::service
  API -->|"admission policy: allowed size, tags, region"| POL{Policy passes?}:::service
  POL -->|"no"| REJ[Rejected with a message]:::risk
  POL -->|"yes"| XR[(Database resource in the team namespace)]:::data
  XR -->|"reconcile loop"| C[Crossplane composition or operator]:::infra
  C -->|"create and keep in sync"| CLOUD[Cloud: RDS instance, subnet group, IAM role, backups]:::infra
  C -->|"connection secret"| SEC[(Secret for the service)]:::data
  C -->|"status: Ready or the cloud error"| XR
  CLOUD -.->|"drift or deletion outside the platform"| C
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*The team asks for what it needs in a few lines; policy, the cloud details and continuous drift correction stay with the platform, and status flows back to where the team looks.*

Treat a platform API like any public API ([3.2](../../03-backend-services/02-http-api-design/README.md)): version it (`v1alpha1`, `v1beta1`, `v1`), never break a served version, publish the schema and examples in the portal, and make errors actionable ("size xlarge is not allowed in the dev environment; use small or medium").

### Security tooling as a platform

Security scanning has the same problem as pipelines: twenty teams wiring their own scanners give twenty configurations, many gaps and findings nobody reads. The platform version:

- **Scanners live in the shared CI templates**, so every repository on the golden path gets secret scanning, dependency and container scanning, static analysis and IaC checks without asking ([9.6](../../09-delivery/06-pipeline-security/README.md)).
- **Results go to one place** in a common format (SARIF for code findings, CycloneDX or SPDX for SBOMs), such as the code host's security dashboard or an aggregator like OWASP DefectDojo, where duplicates are merged and false positives are suppressed once, with a reason.
- **Ownership comes from the catalogue**: each finding is routed to the team that owns the component, with a remediation deadline by severity, and the scorecard shows overdue findings next to the service.
- **Policies are code** (OPA Gatekeeper or Kyverno in the cluster, policy checks in CI), versioned and reviewed like any other platform change, with a documented exception process ([14.11](../11-appsec-and-supply-chain-depth/README.md)).

### Developer portals

A portal such as **Backstage** (a CNCF project created at Spotify), or a commercial equivalent, gives one place for:

- **Software catalogue**: every service, API, library and resource with owner, lifecycle, dependencies and links.
- **Templates** that scaffold golden-path services.
- **Docs as code** (TechDocs) next to the service.
- **Scorecards**: does each service have an owner, SLOs, runbook, recent dependency updates?

The catalogue is only as good as its data: generate entries from repositories and keep ownership in code.

### Measuring the platform

Use DORA metrics (deployment frequency, lead time, change failure rate, recovery time) for teams on and off the platform, plus adoption, time to first deploy for a new service, developer satisfaction surveys and support ticket volume. If adoption is low, interview the teams that left. No single number captures developer productivity; frameworks such as SPACE (satisfaction, performance, activity, communication, efficiency) remind you to combine survey data with system data rather than count commits or pull requests.

## In practice

A Backstage catalogue entry kept in each repository:

```yaml
apiVersion: backstage.io/v1alpha1
kind: Component
metadata:
  name: orders-api
  description: Orders REST API
  annotations:
    github.com/project-slug: acme/orders-api
    backstage.io/techdocs-ref: dir:.
  tags: [go, rest]
spec:
  type: service
  lifecycle: production
  owner: group:team-orders
  system: orders
  providesApis: [orders-api-v1]
  dependsOn: [resource:orders-postgres]
```

A Crossplane v2 API for databases, the developer-facing half (the `Composition` that maps it to cloud resources is owned by the platform team):

```yaml
apiVersion: apiextensions.crossplane.io/v2
kind: CompositeResourceDefinition
metadata:
  name: databases.platform.acme.io
spec:
  scope: Namespaced
  group: platform.acme.io
  names:
    kind: Database
    plural: databases
  versions:
    - name: v1alpha1
      served: true
      referenceable: true
      schema:
        openAPIV3Schema:
          type: object
          properties:
            spec:
              type: object
              properties:
                size:
                  type: string
                  enum: [small, medium, large]
                engineVersion:
                  type: string
                  default: "17"
              required: [size]
---
# What a team writes, in its own namespace
apiVersion: platform.acme.io/v1alpha1
kind: Database
metadata:
  name: orders-db
  namespace: team-orders
spec:
  size: small
```

## Production checklist

- [ ] The platform team has named users, a roadmap and a feedback loop.
- [ ] At least one golden path takes a new service to production with tests, scans, observability and SLOs by default.
- [ ] Every service in the catalogue has an owner, generated from code.
- [ ] Platform capabilities have SLOs, versioning and deprecation policies.
- [ ] Adoption and DORA metrics are tracked and reviewed.
- [ ] Platform APIs are versioned, documented in the portal, validated by policy and report status back to the requesting team.
- [ ] Security scanners run from the shared templates, results land in one place, and findings route to owners from the catalogue.
- [ ] Each platform capability has a declared interaction mode (collaboration while discovering, then X-as-a-service).

## Common mistakes

- **Building the platform in isolation.** Teams ignore it; start from their pain.
- **Mandating instead of attracting.** Forced adoption breeds workarounds.
- **A portal with stale data.** Nobody trusts a catalogue that is wrong; automate it.
- **Too much abstraction.** Hiding Kubernetes entirely makes debugging impossible; expose escape hatches.
- **A platform team that does tickets.** If every request needs a platform engineer, it is not self-service; build the API.
- **Scanners without owners.** Thousands of unrouted findings train everyone to ignore them.

## Summary

- A platform is a product whose users are developers; reduce their cognitive load.
- Golden paths connect templates, CI, infrastructure, GitOps and observability end to end.
- Portals and catalogues make ownership and standards visible.
- Measure adoption and delivery outcomes, not features shipped.
- Team Topologies: four team types, three interaction modes, and cognitive load as the thing a platform reduces.
- Platform APIs extend the Kubernetes API with CRDs, operators or Crossplane compositions, versioned and policy-checked like any public API.
- Security tooling is a platform capability: shared scanners, one results store, routing by ownership.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Camille Fournier and Ian Nowland, *Platform Engineering* (O'Reilly, 2024).
- Matthew Skelton and Manuel Pais, *Team Topologies*, 2nd edition (IT Revolution, 2025).
- CNCF, [Platforms white paper](https://tag-app-delivery.cncf.io/whitepapers/platforms/).

### Watch

- Matthew Skelton and Manuel Pais, [What is platform as a product? Clues from Team Topologies](https://teamtopologies.com/videos-slides/what-is-platform-as-a-product-clues-from-team-topologies).

### Reference

- [Backstage documentation](https://backstage.io/docs/overview/what-is-backstage) and [DORA research](https://dora.dev/).
- [Crossplane documentation: composite resource definitions](https://docs.crossplane.io/latest/composition/composite-resource-definitions/) and the [Kubebuilder book](https://book.kubebuilder.io/).
- [OWASP DefectDojo](https://owasp.org/www-project-defectdojo/) and the [SARIF standard](https://docs.oasis-open.org/sarif/sarif/v2.1.0/sarif-v2.1.0.html).
