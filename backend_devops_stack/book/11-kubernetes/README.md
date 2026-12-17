# Part 11: Kubernetes

Kubernetes for people who deploy to it and run it: the core objects, networking and ingress, packaging with Helm and delivering with GitOps, operating clusters, and securing workloads and clusters.

Roadmaps this part serves: DevOps, DevSecOps.

## What you will be able to do

- Write tested Helm charts and Kustomize overlays, and promote releases through environments with Argo CD or Flux.
- Deploy a service with Deployments, Services, probes, resources and autoscaling.
- Expose services through ingress or the Gateway API, and decide when a service mesh is worth it.
- Package with Helm and deliver with Argo CD or Flux.
- Harden pods and clusters with Pod Security, network policies, admission control and runtime detection.
- Find RBAC paths to cluster-admin, write CEL admission policies, respond to runtime alerts without losing evidence, and choose tenant isolation.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 11.1 | [Kubernetes essentials](01-kubernetes-essentials/README.md) | Core | ~20 min |
| 11.2 | [Kubernetes networking, ingress and service mesh](02-networking-ingress-and-service-mesh/README.md) | Core | ~20 min |
| 11.3 | [Helm, Kubernetes in production and GitOps](03-kubernetes-in-production-and-gitops/README.md) | Core | ~20 min |
| 11.4 | [Operating clusters: upgrades, autoscaling, tenancy](04-operating-clusters/README.md) | Deep | ~20 min |
| 11.5 | [Kubernetes and container security](05-kubernetes-security/README.md) | Core | ~20 min |
| 11.6 | [Helm and GitOps in depth: charts, overlays, Argo CD, Flux and promotion](06-helm-and-gitops-in-depth/README.md) | Deep | ~30 min |
| 11.7 | [Kubernetes security in depth: RBAC escalation, admission policy, runtime detection and multi-tenancy](07-kubernetes-security-in-depth/README.md) | Deep | ~35 min |

On the fast track, read the Core chapters and skip the Deep ones (11.4, 11.6, 11.7) until you need them; no Core chapter depends on a Deep one.
