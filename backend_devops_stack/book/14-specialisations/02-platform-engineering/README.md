# 14.2 Platform engineering: golden paths and developer portals

> Track: **Deep** · Time: ~20 min · Prerequisites: [11.3 Helm, Kubernetes in production and GitOps](../../11-kubernetes/03-kubernetes-in-production-and-gitops/README.md), [10.6 Well-architected reviews and landing zones](../../10-cloud-and-infrastructure/06-well-architected-and-landing-zones/README.md)
>
> You will be able to: treat an internal platform as a product with users, build a golden path from template to production, run a developer portal with a software catalogue, and measure whether the platform actually helps.

## Why this matters

As an organisation grows, every team rebuilds the same pipeline, Kubernetes manifests, dashboards and secrets setup, each slightly differently and each with its own security gaps. Platform engineers build the shared, self-service layer that makes the right way the easy way. The day-to-day mix is product work (talking to developer teams, prioritising), infrastructure and automation, and documentation. The classic failure is building a platform nobody asked for; the role is as much about adoption as technology.

## The essentials

### Platform as a product

From *Team Topologies* (Skelton and Pais): a platform team serves stream-aligned teams by reducing their cognitive load, offering capabilities "as a service" with clear interfaces. In practice:

- **Users and research**: interview teams, watch onboarding, measure time to first deploy.
- **Thinnest viable platform**: start with documentation and templates; add automation only where it pays.
- **Optional but attractive**: teams adopt because it is better, not because it is mandated; keep escape hatches.
- **Roadmap and support**: versioning, deprecations, office hours, a support channel and an SLO for the platform itself.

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

### Developer portals

A portal such as **Backstage** (a CNCF project created at Spotify), or a commercial equivalent, gives one place for:

- **Software catalogue**: every service, API, library and resource with owner, lifecycle, dependencies and links.
- **Templates** that scaffold golden-path services.
- **Docs as code** (TechDocs) next to the service.
- **Scorecards**: does each service have an owner, SLOs, runbook, recent dependency updates?

The catalogue is only as good as its data: generate entries from repositories and keep ownership in code.

### Measuring the platform

Use DORA metrics (deployment frequency, lead time, change failure rate, recovery time) for teams on and off the platform, plus adoption, time to first deploy for a new service, developer satisfaction surveys and support ticket volume. If adoption is low, interview the teams that left.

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

## Production checklist

- [ ] The platform team has named users, a roadmap and a feedback loop.
- [ ] At least one golden path takes a new service to production with tests, scans, observability and SLOs by default.
- [ ] Every service in the catalogue has an owner, generated from code.
- [ ] Platform capabilities have SLOs, versioning and deprecation policies.
- [ ] Adoption and DORA metrics are tracked and reviewed.

## Common mistakes

- **Building the platform in isolation.** Teams ignore it; start from their pain.
- **Mandating instead of attracting.** Forced adoption breeds workarounds.
- **A portal with stale data.** Nobody trusts a catalogue that is wrong; automate it.
- **Too much abstraction.** Hiding Kubernetes entirely makes debugging impossible; expose escape hatches.

## Summary

- A platform is a product whose users are developers; reduce their cognitive load.
- Golden paths connect templates, CI, infrastructure, GitOps and observability end to end.
- Portals and catalogues make ownership and standards visible.
- Measure adoption and delivery outcomes, not features shipped.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Camille Fournier and Ian Nowland, *Platform Engineering* (O'Reilly, 2024).
- Matthew Skelton and Manuel Pais, *Team Topologies* (IT Revolution).
- CNCF, [Platforms white paper](https://tag-app-delivery.cncf.io/whitepapers/platforms/).

### Watch

- Matthew Skelton and Manuel Pais, [What is platform as a product? Clues from Team Topologies](https://teamtopologies.com/videos-slides/what-is-platform-as-a-product-clues-from-team-topologies).

### Reference

- [Backstage documentation](https://backstage.io/docs/overview/what-is-backstage) and [DORA research](https://dora.dev/).
