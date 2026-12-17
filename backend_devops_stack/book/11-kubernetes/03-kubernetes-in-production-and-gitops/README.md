# 11.3 Helm, Kubernetes in production and GitOps

> Track: **Core** · Time: ~20 min · Prerequisites: [11.1 Kubernetes essentials](../01-kubernetes-essentials/README.md), [10.3 Infrastructure as code](../../10-cloud-and-infrastructure/03-infrastructure-as-code/README.md)
>
> You will be able to: package manifests with Helm or Kustomize, deploy with GitOps (Argo CD or Flux), configure autoscaling, disruption budgets, zone spreading and network policies, expose services with the Gateway API, and plan cluster upgrades.

## Why this matters

Getting a pod running is easy; keeping dozens of services healthy through node upgrades, traffic spikes, zone failures and hundreds of deploys a week is not. Production Kubernetes is mostly about a few extra objects (autoscalers, disruption budgets, spread constraints, policies) and one discipline: the cluster's state comes from git, not from people running `kubectl apply`.

## The essentials

### Packaging: Helm and Kustomize

- **Helm** packages manifests as charts with templated values; it is how most third-party software (databases, ingress controllers, monitoring) is distributed. Templates get hard to read when overused.
- **Kustomize** (built into `kubectl`) layers plain-YAML patches: a `base` plus `overlays/staging` and `overlays/prod`. Good for your own services.

Many teams use Helm for third-party components and Kustomize (or a simple Helm chart) for their own.

### GitOps

The OpenGitOps principles: the desired state is **declarative**, **versioned and immutable** (in git), **pulled automatically** by agents in the cluster, and **continuously reconciled**.

```mermaid
flowchart LR
  CI[CI builds image]:::service -->|"commit: new image digest"| G[(Git: environment repo)]:::data
  A[Argo CD or Flux in cluster]:::infra -->|"pulls desired state"| G
  A -->|"apply and reconcile"| K[Cluster]:::infra
  K -->|"status, drift"| A
  Dev[Manual kubectl edit]:::risk -.->|"drift detected and reverted"| K
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*In GitOps the cluster pulls its desired state from Git, so every change is a reviewed commit and CI never needs credentials to the cluster.*

Benefits: every change is a reviewed commit; rollback is `git revert`; drift (someone's manual `kubectl edit`) is detected and reverted; the cluster needs no inbound CI credentials. Argo CD (with a UI) and Flux are the two CNCF-graduated tools.

### Autoscaling

- **HorizontalPodAutoscaler (HPA)** changes replica count from metrics: CPU utilisation relative to requests (so requests must be right), memory, or custom metrics such as requests per second or queue lag (KEDA is a popular event-driven autoscaler).
- **Cluster autoscaling** (Cluster Autoscaler, or Karpenter on AWS and elsewhere) adds and removes nodes when pods do not fit or nodes are idle.
- **VerticalPodAutoscaler** recommends or sets requests; useful in recommendation mode to right-size.

Set `minReplicas` high enough to survive losing a zone, and remember scaling takes time (new nodes take minutes): keep headroom for spikes.

### Staying up through disruption

- **PodDisruptionBudget** (PDB): "at most one orders pod may be voluntarily evicted at a time" protects you during node drains and cluster upgrades.
- **Topology spread constraints** spread replicas across zones and nodes, so one zone failure leaves capacity.
- **Priority classes** ensure critical workloads are scheduled first under pressure.

```yaml
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata: { name: orders }
spec:
  maxUnavailable: 1
  selector: { matchLabels: { app: orders } }
```

### Traffic in: Ingress and the Gateway API

Ingress was the original API for HTTP routing into a cluster. The **Gateway API** is its successor: role-oriented (platform teams own Gateways, app teams own HTTPRoutes), more expressive (header matching, traffic splitting for canaries), and implemented by many controllers (Envoy Gateway, Istio, Cilium, cloud load balancers, NGINX Gateway Fabric and others). Note that the widely used community **ingress-nginx** controller was retired: Kubernetes announced in November 2025 that maintenance would end in March 2026, and new setups should use a Gateway API implementation.

### Security basics

- **RBAC**: least-privilege roles per team and per service account; no cluster-admin for applications.
- **NetworkPolicies**: default-deny traffic between namespaces and allow only what is needed (requires a CNI that enforces them).
- **Pod Security Standards** (`restricted` profile): non-root, no privilege escalation, read-only root filesystem where possible.
- **Admission policies** (Kyverno, OPA Gatekeeper, or built-in ValidatingAdmissionPolicy) to enforce rules such as "images must be signed and come from our registry".

### Upgrades

Kubernetes releases a minor version about three times a year and each is supported for roughly a year upstream; managed providers follow with their own windows. Plan regular upgrades: read the deprecation notes, test in staging, upgrade the control plane, then node pools (PDBs make this safe). Falling far behind turns each upgrade into a project.

### Multi-tenancy and cost

Namespaces per team, ResourceQuotas and LimitRanges per namespace, and cost allocation by labels (chapter 12.6).

## Production checklist

- [ ] Cluster state for every environment is in git and reconciled by Argo CD or Flux.
- [ ] HPAs on stateless services, with min replicas that survive a zone loss; cluster autoscaling enabled.
- [ ] PodDisruptionBudgets for every replicated service; topology spread across zones.
- [ ] Ingress uses a maintained Gateway API (or Ingress) implementation with TLS.
- [ ] RBAC least privilege; default-deny NetworkPolicies; restricted Pod Security; admission policies for image provenance.
- [ ] An upgrade calendar keeps clusters within supported versions.
- [ ] Quotas and labels per team for capacity and cost.

## Common mistakes

- **`kubectl apply` from laptops in production.** No review, no history, drift.
- **HPA on CPU with wrong requests.** Scaling decisions are based on a meaningless percentage.
- **No PDBs.** A node drain takes all replicas down at once.
- **All replicas in one zone.** The scheduler does not spread by default unless told.
- **Staying on an unmaintained ingress controller or an old cluster version.** Security fixes stop.

## Summary

- Helm for third-party packages, Kustomize or simple charts for your own services.
- GitOps: git is the source of truth; Argo CD or Flux pull and reconcile; rollback is a revert.
- HPA plus cluster autoscaling for elasticity; PDBs and zone spreading for resilience.
- Use the Gateway API for traffic in; ingress-nginx is retired (as of March 2026).
- RBAC, NetworkPolicies, Pod Security and admission policies; upgrade on a schedule.

For chart authoring and testing, Kustomize components, repository layout and promotion, Argo CD ApplicationSets and sync waves, Flux, and secrets in Git, read the Deep chapter [11.6 Helm and GitOps in depth](../06-helm-and-gitops-in-depth/README.md).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Josh Rosso, Rich Lander, Alex Brand and John Harris, *Production Kubernetes* (O'Reilly, 2021). Building and running platforms on Kubernetes.
- Bilgin Ibryam and Roland Huß, *Kubernetes Patterns*, 2nd ed. (O'Reilly, 2023).
- [OpenGitOps principles](https://opengitops.dev/).
- Kubernetes blog, [Ingress NGINX Retirement: What You Need to Know](https://kubernetes.io/blog/2025/11/11/ingress-nginx-retirement/) (November 2025).

### Watch

- [CNCF YouTube channel](https://www.youtube.com/@cncf): KubeCon talks on Argo CD, Flux, Gateway API, autoscaling and upgrades.

### Reference

- [Argo CD](https://argo-cd.readthedocs.io/) and [Flux](https://fluxcd.io/flux/) documentation.
- [Helm](https://helm.sh/docs/) and [Kustomize](https://kubectl.docs.kubernetes.io/references/kustomize/) documentation.
- [Gateway API](https://gateway-api.sigs.k8s.io/).
- Kubernetes: [Horizontal Pod Autoscaling](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/), [Pod disruption budgets](https://kubernetes.io/docs/concepts/workloads/pods/disruptions/), [Network Policies](https://kubernetes.io/docs/concepts/services-networking/network-policies/), [Pod Security Standards](https://kubernetes.io/docs/concepts/security/pod-security-standards/), [Version skew policy and release support](https://kubernetes.io/releases/).
- [KEDA](https://keda.sh/) and [Karpenter](https://karpenter.sh/).
