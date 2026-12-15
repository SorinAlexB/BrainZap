# 11.4 Operating clusters: upgrades, autoscaling, tenancy

> Track: **Deep** · Time: ~20 min · Prerequisites: [11.3 Helm, Kubernetes in production and GitOps](../03-kubernetes-in-production-and-gitops/README.md), [12.6 Cloud cost and FinOps](../../12-operations/06-cost-and-finops/README.md)
>
> You will be able to: upgrade a cluster every few months without downtime, scale pods and nodes automatically and cheaply, and share one cluster between teams with clear isolation and fair resource limits.

## Why this matters

Creating a Kubernetes cluster takes minutes; operating it for years is the real job. Kubernetes ships about three minor releases a year and each is supported for roughly fourteen months (as of December 2026), so a cluster that is not upgraded falls out of support within a year and a half. Nodes cost money every hour whether pods use them or not, and a cluster shared by several teams needs rules so one team's runaway job does not starve the rest. This chapter is the day-2 playbook.

## The essentials

### Upgrades

- **Order**: control plane first, then node pools, one minor version at a time. Managed services (EKS, GKE, AKS) upgrade the control plane for you on request or on a schedule; you still own add-ons and nodes.
- **Version skew**: the kubelet on nodes may lag the API server by up to three minor versions, which gives room to upgrade nodes gradually, but never run nodes newer than the control plane.
- **Deprecated APIs**: removed API versions are the main breakage. Before each upgrade scan manifests and Helm charts (tools such as `pluto` or `kubent`) and read the release notes.
- **Add-ons**: CNI, CSI drivers, ingress controller, cert-manager, metrics server and operators each have a compatibility matrix; upgrade them as part of the plan.
- **Nodes**: replace rather than patch. Create a new node pool on the new version (or let the provider surge nodes), cordon and drain the old ones, and delete them. Draining respects **PodDisruptionBudgets**, so every important workload needs one and must run at least two replicas.
- **Blue/green clusters**: for risky jumps or many-cluster fleets, build a new cluster, move traffic gradually, and delete the old one. It needs GitOps ([11.3](../03-kubernetes-in-production-and-gitops/README.md)) and stateless workloads to be practical.

```mermaid
flowchart LR
  Plan[Read release notes,<br/>scan deprecated APIs]:::note -->|"fix manifests"| Stg[Upgrade staging cluster]:::infra
  Stg -->|"soak and smoke tests pass"| CP[Upgrade production<br/>control plane]:::infra
  Stg -->|"tests fail"| Fix[Fix workloads or add-ons]:::risk
  Fix -->|"retry"| Stg
  CP -->|"upgrade add-ons"| Add[CNI, CSI, ingress, operators]:::service
  Add -->|"new node pool on new version"| Nodes[Surge new nodes]:::infra
  Nodes -->|"cordon and drain old nodes,<br/>PDBs keep replicas up"| Drain[Old nodes empty]:::service
  Drain -->|"delete old pool"| Done[Cluster on new version]:::service
  Drain -->|"errors or SLO burn"| Roll[Pause, move pods back<br/>to old pool]:::risk
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The control plane cannot easily be downgraded, so the safety net is staging first and keeping the old node pool until the new one is proven.*

### Autoscaling: three layers

| Layer | What it scales | Signal | Tools |
| --- | --- | --- | --- |
| Horizontal pod autoscaling | Replicas of a workload | CPU, memory, custom or external metrics (queue length, RPS) | HPA, KEDA |
| Vertical sizing | Requests and limits of pods | Observed usage over time | VPA (often in recommendation mode) |
| Node autoscaling | Number and type of nodes | Pending pods that do not fit, idle nodes | Cluster Autoscaler, Karpenter, GKE Autopilot |

Rules that make autoscaling work:

- **Requests must be honest.** The scheduler and node autoscaler use requests, not real usage. Requests far above usage waste money; far below cause noisy neighbours and evictions. Use VPA recommendations or observed metrics to set them.
- **Scale on the right signal.** CPU fits CPU-bound web services; queue depth (KEDA) fits workers ([3.5](../../03-backend-services/05-queues-and-background-jobs/README.md)); scale to zero for rarely used workers.
- **Mind the delays.** New nodes take a minute or more; keep a little headroom (a low-priority placeholder deployment is a common trick) for spiky traffic.
- **Consolidate.** Karpenter and Cluster Autoscaler can remove underused nodes and repack pods; combine with spot or preemptible capacity for stateless workloads, with on-demand capacity for the rest ([12.6](../../12-operations/06-cost-and-finops/README.md)).

### Tenancy: sharing a cluster

```mermaid
flowchart TB
  subgraph Cluster[Shared production cluster]
    subgraph NSA[Namespace team-orders]
      QA[ResourceQuota and LimitRange]:::note
      RA[RBAC: team-orders group edits only here]:::service
      NPA[NetworkPolicy: default deny,<br/>allow from ingress]:::service
      PodsA[orders pods]:::service
    end
    subgraph NSB[Namespace team-search]
      QB[ResourceQuota and LimitRange]:::note
      PodsB[search pods]:::service
    end
    Sys[Platform namespaces:<br/>ingress, monitoring, policy engine]:::infra
  end
  IdP[SSO groups]:::client -->|"mapped to RoleBindings"| RA
  PodsB -.->|"blocked by NetworkPolicy"| PodsA
  Sys -->|"admission policies:<br/>no privileged pods, required labels"| PodsA
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Namespace-per-team tenancy combines quotas, RBAC, network policies and admission policies; it suits teams in one company, not hostile tenants.*

Options, from weakest to strongest isolation:

- **Namespace per team** (soft multi-tenancy): ResourceQuota, LimitRange, RBAC, NetworkPolicy and admission policy (Pod Security Admission, Kyverno or Gatekeeper, see [11.5](../05-kubernetes-security/README.md)). Cheap and common.
- **Virtual clusters** (for example vcluster): each tenant gets its own API server inside a shared cluster; useful for preview environments and teams that need cluster-scoped resources.
- **Dedicated node pools** with taints and tolerations for noisy or sensitive workloads.
- **Cluster per tenant or per environment**: strongest isolation, highest cost and operations load. Required for untrusted code from customers ([13.1](../../13-saas/01-multi-tenancy/README.md)).

## In practice

A team namespace baseline, applied by the platform for every new team:

```yaml
apiVersion: v1
kind: ResourceQuota
metadata: { name: team-quota, namespace: team-orders }
spec:
  hard:
    requests.cpu: "20"
    requests.memory: 64Gi
    limits.memory: 96Gi
    pods: "200"
---
apiVersion: v1
kind: LimitRange
metadata: { name: defaults, namespace: team-orders }
spec:
  limits:
    - type: Container
      defaultRequest: { cpu: 100m, memory: 128Mi }
      default: { memory: 512Mi }
---
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata: { name: orders-api, namespace: team-orders }
spec:
  minAvailable: 2
  selector: { matchLabels: { app: orders-api } }
```

The LimitRange gives every container a request so scheduling and autoscaling stay honest; the PDB keeps two API pods up while nodes are drained during upgrades.

## Production checklist

- [ ] Clusters are within the provider's supported versions, with an upgrade every release cycle on the calendar.
- [ ] Deprecated APIs are scanned in CI, and add-on versions are tracked against compatibility matrices.
- [ ] Every important workload has two or more replicas and a PodDisruptionBudget.
- [ ] Requests are based on observed usage; HPA or KEDA scales workloads, and a node autoscaler consolidates idle capacity.
- [ ] Each team namespace has quotas, default limits, RBAC from SSO groups and default-deny network policies.
- [ ] Upgrades are rehearsed on staging and can be paused with the old node pool still available.

## Common mistakes

- **Skipping upgrades for a year.** Then several versions and removed APIs arrive at once, under deadline pressure.
- **No PodDisruptionBudgets.** A node drain takes down every replica of a service at the same moment.
- **Requests copied from a template.** Nodes sit half empty while the bill grows, or pods are evicted under load.
- **Autoscaling a stateful database like a web service.** Scale stateful systems deliberately, or use a managed service.
- **Namespaces as a security boundary for untrusted tenants.** They share a kernel and a control plane; use separate clusters or sandboxed runtimes.

## Summary

- Upgrade regularly: staging first, control plane, add-ons, then replace nodes with PDBs protecting workloads.
- Autoscale at three layers: pods horizontally, sizes vertically, nodes by pending pods, all based on honest requests.
- Share clusters with namespace guardrails; choose stronger isolation as trust between tenants decreases.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Josh Rosso, Rich Lander, Alex Brand and John Harris, *Production Kubernetes* (O'Reilly, 2021).
- Kubernetes documentation, [Version skew policy](https://kubernetes.io/releases/version-skew-policy/) and [Multi-tenancy](https://kubernetes.io/docs/concepts/security/multi-tenancy/).

### Watch

- [Embracing Karpenter to scale, optimize and upgrade Kubernetes](https://media.ccc.de/v/ghent2025-614-embracing-karpenter-to-scale-optimize-upgrade-kubernetes) (Config Management Camp, Ghent 2025).

### Reference

- [Horizontal Pod Autoscaling](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/), [KEDA](https://keda.sh/docs/), [Karpenter](https://karpenter.sh/docs/), [Cluster Autoscaler](https://github.com/kubernetes/autoscaler/tree/master/cluster-autoscaler).
- [Safely drain a node](https://kubernetes.io/docs/tasks/administer-cluster/safely-drain-node/) and [vcluster](https://www.vcluster.com/docs).
