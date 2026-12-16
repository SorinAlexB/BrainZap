# 11.1 Kubernetes essentials

> Track: **Core** · Time: ~20 min · Prerequisites: [9.1 Containers and Docker](../../09-delivery/01-containers-and-docker/README.md), [3.1 Anatomy of a production service](../../03-backend-services/01-anatomy-of-a-production-service/README.md)
>
> You will be able to: explain the Kubernetes control loop and core objects, deploy a service with a Deployment, Service, ConfigMap and Secret, set probes and resource requests and limits, and debug a failing pod.

## Why this matters

Kubernetes has become the common platform for running containers at scale across clouds and data centres. Even teams that use a managed container platform meet its concepts everywhere. Most Kubernetes incidents come from a handful of misunderstood basics: missing resource requests, probes that restart healthy pods, a Service selector that matches nothing, a container that ignores SIGTERM.

## The essentials

### The model: desired state and controllers

You declare the desired state in YAML objects and send them to the API server. **Controllers** run loops that compare desired and actual state and act to close the gap: if a pod dies, the Deployment's ReplicaSet creates another. You never tell Kubernetes "start a container"; you say "there should be three replicas of this".

```mermaid
flowchart LR
  U[kubectl apply or GitOps]:::client -->|"desired state"| API[API server]:::infra
  API -->|"stores"| E[(etcd)]:::data
  API -->|"unscheduled pods"| SCH[Scheduler: picks a node]:::infra
  API -->|"watch and reconcile"| CM[Controllers]:::infra
  API -->|"pods for this node"| K[kubelet on each node]:::service
  K -->|"starts containers, reports status"| API
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
```

*Everything goes through the API server: you declare desired state, controllers and the scheduler act on it, and kubelets make it real on the nodes.*

The control plane (API server, etcd, scheduler, controllers) is run for you by managed offerings (EKS, GKE, AKS).

### Core objects

| Object | What it is |
| --- | --- |
| Pod | One or more containers that share network and storage; the unit of scheduling; disposable |
| Deployment | Manages ReplicaSets to keep N identical pods running and does rolling updates |
| Service | Stable DNS name and virtual IP that load-balances to pods matching a label selector |
| ConfigMap / Secret | Configuration and sensitive values, injected as environment variables or files |
| Namespace | A scope for names, quotas and access policies |
| Job / CronJob | Run-to-completion work, once or on a schedule (migrations, reports) |
| StatefulSet | Pods with stable identities and their own volumes (databases, brokers); prefer managed data services |
| Ingress / Gateway | HTTP routing from outside the cluster to Services (chapter 11.3) |

### A complete minimal deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: { name: orders, labels: { app: orders } }
spec:
  replicas: 3
  selector: { matchLabels: { app: orders } }
  template:
    metadata: { labels: { app: orders } }
    spec:
      securityContext: { runAsNonRoot: true }
      containers:
        - name: orders
          image: ghcr.io/example/orders@sha256:<digest>
          ports: [{ containerPort: 8080 }]
          envFrom:
            - configMapRef: { name: orders-config }
            - secretRef: { name: orders-secrets }
          resources:
            requests: { cpu: 250m, memory: 256Mi }
            limits: { memory: 256Mi }
          readinessProbe: { httpGet: { path: /readyz, port: 8080 }, periodSeconds: 5 }
          livenessProbe: { httpGet: { path: /healthz, port: 8080 }, periodSeconds: 10, failureThreshold: 3 }
          startupProbe: { httpGet: { path: /healthz, port: 8080 }, failureThreshold: 30, periodSeconds: 2 }
      terminationGracePeriodSeconds: 30
---
apiVersion: v1
kind: Service
metadata: { name: orders }
spec:
  selector: { app: orders }
  ports: [{ port: 80, targetPort: 8080 }]
```

Other pods reach it at `http://orders` (same namespace) or `orders.<namespace>.svc.cluster.local`.

### Requests and limits

- **Requests** are what the scheduler reserves for the container; a pod is only placed on a node with that much unreserved capacity. Set them from observed usage.
- **Limits** cap usage. Exceeding the **memory** limit gets the container OOM-killed. Exceeding a **CPU** limit throttles it, which can add large latency spikes; many teams set memory limits equal to requests and leave CPU unlimited or generous.
- Pods without requests can be packed onto overloaded nodes and are first to be evicted under pressure.

### Probes

Same rules as chapter 3.1: readiness controls traffic, liveness restarts, startup protects slow starters. Never check shared dependencies in liveness.

### Rolling updates and shutdown

A Deployment replaces pods gradually (`maxSurge`, `maxUnavailable`). When a pod is terminated, Kubernetes removes it from Service endpoints and sends SIGTERM at roughly the same time, so the app should keep serving for a few seconds after SIGTERM before draining (a short sleep, or a `preStop` hook), then finish within `terminationGracePeriodSeconds`.

### Debugging

```bash
kubectl get pods -o wide                       # status, restarts, node
kubectl describe pod <pod>                     # events: scheduling, pulls, probe failures, OOMKilled
kubectl logs <pod> --previous                  # logs of the crashed container
kubectl get endpointslices -l kubernetes.io/service-name=orders   # does the Service match any pods?
kubectl exec -it <pod> -- sh                   # if the image has a shell; else kubectl debug
kubectl rollout undo deployment/orders         # roll back
```

| Status | Usual cause |
| --- | --- |
| `Pending` | No node has enough requested CPU or memory, or a volume or node selector cannot be satisfied |
| `ImagePullBackOff` | Wrong image name or tag, or missing registry credentials |
| `CrashLoopBackOff` | The process exits on start: bad config, missing secret, failing migration |
| `OOMKilled` | Memory limit too low or a leak |
| Running but no traffic | Readiness failing, or Service selector does not match pod labels |

## Production checklist

- [ ] Images referenced by digest; pods run as non-root.
- [ ] Every container has CPU and memory requests and a memory limit.
- [ ] Readiness, liveness and startup probes follow chapter 3.1 rules.
- [ ] At least two replicas (three for important services), spread across zones.
- [ ] Graceful shutdown handles the endpoint-removal race (short delay or preStop) within the grace period.
- [ ] Config in ConfigMaps, secrets in Secrets (encrypted at rest) or synced from a secrets manager.
- [ ] Namespaces per team or service, with RBAC.

## Common mistakes

- **No resource requests.** Noisy neighbours and unpredictable evictions.
- **Tight CPU limits.** Throttling causes latency spikes at low average CPU.
- **Liveness probes on the database.** Restart storms during database blips.
- **Labels that do not match the Service selector.** The Service has no endpoints.
- **Running stateful databases in the cluster without the expertise.** Use a managed database unless you have a strong reason.

## Summary

- Kubernetes reconciles declared desired state through controllers; you declare, it converges.
- Deployments run replicated pods; Services give them a stable name; ConfigMaps and Secrets configure them.
- Requests drive scheduling; memory limits kill, CPU limits throttle.
- Probes and graceful shutdown make rolling updates lossless.
- Debug with `describe`, `logs --previous` and endpoint checks; know the common statuses.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Brendan Burns, Joe Beda, Kelsey Hightower and Lachlan Evenson, *Kubernetes: Up and Running*, 3rd ed. (O'Reilly, 2022). The standard introduction, by Kubernetes co-founders.
- Brendan Burns, Brian Grant, David Oppenheimer, Eric Brewer and John Wilkes, "Borg, Omega, and Kubernetes", *ACM Queue* 14(1), 2016, [link](https://queue.acm.org/detail.cfm?id=2898444). Where the design came from.
- LearnKube (formerly Learnk8s), [articles](https://learnkube.com/blog), especially on graceful shutdown and on setting CPU and memory requests and limits.

### Watch

- TechWorld with Nana, [YouTube channel](https://www.youtube.com/@TechWorldwithNana): a widely recommended free Kubernetes beginners course.
- Kelsey Hightower, [Kubernetes The Hard Way](https://github.com/kelseyhightower/kubernetes-the-hard-way): not a video, but the classic hands-on tutorial that builds a cluster by hand so you understand every component.

### Reference

- [Kubernetes documentation](https://kubernetes.io/docs/home/), especially Concepts, [Resource Management for Pods and Containers](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/), and [Debug Pods](https://kubernetes.io/docs/tasks/debug/debug-application/debug-pods/).
- [kubectl reference](https://kubernetes.io/docs/reference/kubectl/).
