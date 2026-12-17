# 14.6 Kubernetes internals: control plane, operators, eBPF

> Track: **Deep** · Time: ~40 min · Prerequisites: [11.4 Operating clusters: upgrades, autoscaling, tenancy](../../11-kubernetes/04-operating-clusters/README.md), [11.5 Kubernetes and container security](../../11-kubernetes/05-kubernetes-security/README.md)
>
> You will be able to: trace what happens inside the control plane when you apply a manifest, explain resource versions, watches, conflicts and API priority and fairness, run etcd safely, predict scheduling and eviction from requests, limits and QoS classes, follow a Service connection through kube-proxy or eBPF, write a controller that reconciles a custom resource with informers, queues and leader election, and explain how eBPF powers modern networking, observability and security in clusters.

## Why this matters

Platform and infrastructure engineers who run Kubernetes at scale eventually need to know how it works inside: to debug a stuck rollout, tune etcd, extend the API with their own resources, or choose between CNI plugins. Kubernetes is a set of independent control loops around a shared, versioned database, and once that model clicks, operators, admission webhooks and most failure modes make sense.

## The essentials

### The control plane

```mermaid
sequenceDiagram
  participant U as kubectl apply
  participant A as API server
  participant AD as Admission chain
  participant E as etcd
  participant DC as Deployment controller
  participant S as Scheduler
  participant K as Kubelet on node 3
  U->>A: Deployment orders-api, 3 replicas
  A->>A: authenticate and authorise (RBAC)
  A->>AD: mutating webhooks, then validating webhooks and policies
  AD-->>A: allowed
  A->>E: persist object, new resourceVersion
  E-->>DC: watch event via API server
  DC->>A: create ReplicaSet, then 3 Pods
  A-->>S: watch event, Pods without node
  S->>A: bind each Pod to a node
  A-->>K: watch event, Pod bound to node 3
  K->>K: pull image via CRI, set up network via CNI, mount volumes via CSI
  K->>A: update Pod status Running and Ready
```

*Every component only talks to the API server and reacts to watched changes; nothing calls the scheduler or kubelet directly, which is why the system heals itself.*

- **API server**: the only component that talks to etcd; authentication, authorisation, admission, validation, versioning, watches.
- **etcd**: the Raft-replicated key-value store ([14.1](../01-distributed-systems-engineer/README.md)); keep it on fast disks, compact and defragment, back it up ([12.5](../../12-operations/05-backups-and-disaster-recovery/README.md)).
- **Controllers** (in kube-controller-manager and elsewhere): loops that compare desired state (spec) with actual state (status) and act.
- **Scheduler**: filters nodes that fit, scores them, binds the pod.
- **Kubelet**: makes pods on its node real through the CRI (containerd), CNI and CSI plugins.

### API machinery: versions, watches, conflicts and fairness

Every object carries a `resourceVersion`, etcd's revision at its last change. Three behaviours follow from it.

- **Optimistic concurrency.** An update must send the `resourceVersion` it read; if someone changed the object in between, the API server returns 409 Conflict and the client re-reads and retries. Controllers hit this constantly and must treat it as normal, not as an error to alert on.
- **List, then watch.** Clients list a collection once and then watch from that version for changes. If they fall too far behind (etcd has compacted the history), the watch returns 410 Gone and they must list again; bookmarks keep long watches resumable. A thousand clients re-listing at once after an API server restart is a classic overload.
- **Server-side apply** records which *field manager* owns each field (`kubectl`, `argocd`, `hpa-controller`). Two managers setting the same field produce a conflict instead of a silent overwrite, which is how GitOps tools and autoscalers can share one object ([11.3](../../11-kubernetes/03-kubernetes-in-production-and-gitops/README.md)).

**API Priority and Fairness** protects the API server from its own clients: requests are classified by FlowSchemas into priority levels with their own concurrency shares and queues, so a runaway controller listing all pods cannot starve the kubelets' status updates or the leader elections. Watch `apiserver_flowcontrol_rejected_requests_total` and give heavy in-house controllers their own FlowSchema.

**Admission without webhooks.** Webhooks are external HTTP calls in the write path, so their latency and availability become the cluster's. `ValidatingAdmissionPolicy` (GA since Kubernetes 1.30) expresses rules in CEL that the API server evaluates in-process ("every Deployment in `prod-*` namespaces sets resource limits"), and a mutating equivalent is following. Use them for simple rules and keep webhooks (Kyverno, Gatekeeper) for what CEL cannot express; for every remaining webhook set a short `timeoutSeconds`, a `namespaceSelector` that excludes `kube-system`, and a `failurePolicy` chosen per rule.

### etcd in production

etcd is a Raft cluster: three members tolerate one failure, five tolerate two, and more members make writes slower, not safer. Its performance is the disk's: every write waits for a WAL `fsync` on a majority, so give it dedicated low-latency SSDs and alert when `etcd_disk_wal_fsync_duration_seconds` p99 exceeds about 10 ms or leader changes become frequent. The database has a size quota (2 GiB by default; about 8 GiB is the recommended ceiling) and hitting it turns the cluster read-only with an `NOSPACE` alarm. History is compacted automatically by the API server, but the freed space is only returned by `etcdctl defrag`, one member at a time. Large clusters move Events to a separate etcd. Snapshot it on a schedule (`etcdctl snapshot save`) and rehearse a restore, because a restore is how you recover from accidental deletion of a whole namespace. Managed control planes (EKS, GKE, AKS) do all of this for you, which is a large part of their value.

### Scheduling, resources and eviction

The scheduler runs a pipeline of plugins for each pending pod: **filter** nodes that cannot run it (not enough requested CPU or memory, taints the pod does not tolerate, node affinity, volume zone, topology spread constraints), **score** the rest (spread, image locality, balanced use), then **bind**. Priority classes let important pods **preempt** lower ones when nothing fits. The scheduler reads *requests*, never actual use: a node can be "full" at 20% CPU if pods request more than they use, and an over-committed node can run out of memory when pods use more than they requested.

**QoS classes** follow from requests and limits: *Guaranteed* (requests equal limits for every container), *Burstable* (some requests), *BestEffort* (none). When a node runs short of memory the kubelet evicts pods before the kernel OOM killer acts, BestEffort first, then Burstable pods using most above their requests; Guaranteed last. Set memory requests close to real use and a memory limit; CPU limits are often better left off for latency-sensitive services, because CFS throttling adds tail latency while requests already guarantee a share (measure both ways). GPUs and other devices are requested through device plugins or, since Kubernetes 1.34, Dynamic Resource Allocation, which lets a pod ask for devices by attributes.

### Networking inside the node

A Service's virtual IP is not bound anywhere. The EndpointSlice controller tracks which ready pods back each Service, and on every node **kube-proxy** programs the kernel to rewrite connections to the virtual IP into one of those pod addresses: with iptables rules (long chains that slow down at tens of thousands of Services), or with nftables (the newer mode, GA since 1.33). **Cilium** replaces kube-proxy entirely with eBPF hash maps, which stay fast at any scale and carry pod identity for network policy. The CNI plugin, called by the kubelet when a pod sandbox starts, gives the pod its interface and address. For service meshes, the choice is now between per-pod sidecars (Istio classic, Linkerd), per-node proxies (Istio ambient mode, GA since late 2024) and eBPF-based meshes (Cilium), trading isolation and features against overhead.

### Extending Kubernetes: CRDs and operators

A **CustomResourceDefinition** adds a new resource type; an **operator** is a controller that reconciles it, encoding operational knowledge (for example creating a database with backups and failover from one `PostgresCluster` object; CloudNativePG and others do this).

Controller rules:

- **Level-triggered, idempotent reconcile**: given the current object, converge; do not rely on seeing every event.
- **Owner references** for garbage collection of children; **finalizers** for clean-up of external resources.
- **Status and conditions** report progress; use `observedGeneration`.
- **Requeue with back-off** on errors; never block.
- Frameworks: **Kubebuilder** and controller-runtime (Go), Operator SDK, and kopf (Python).

### Inside a controller

```mermaid
flowchart LR
  API[(API server)]:::infra -->|"list then watch"| INF[Informer: shared cache of objects]:::service
  INF -->|"add, update, delete events: enqueue the key, not the object"| WQ[Rate-limited work queue, keys deduplicated]:::async
  WQ -->|"one key at a time per worker"| REC[Reconcile: read cache, compare spec with world]:::service
  REC -->|"create, update, patch children; update status with observedGeneration"| API
  REC -->|"done"| WQ
  REC -.->|"error or 409 conflict: requeue with exponential back-off"| WQ
  REC -.->|"external resource left behind on delete"| FIN[Finalizer blocks deletion until clean-up succeeds]:::risk
  LE[Leader election lease]:::note -.->|"only the leader's workers run"| REC
  WQ -.->|"watch falls behind: 410 Gone, relist"| INF
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef async fill:#FCE7F3,stroke:#BE185D,color:#831843
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Events only say "look at this key again"; the reconcile reads the current state and converges, so lost or duplicated events do no harm.*

controller-runtime (under Kubebuilder and Operator SDK) wires this up for you, but the parts explain the behaviour you will debug. Informers keep a local cache, so reads in a reconcile are cheap and may be slightly stale; write with the version you read and let conflicts requeue. The queue deduplicates keys, so a burst of fifty updates to one object becomes one or two reconciles. Run two replicas with leader election so a crashed controller is replaced in seconds. `generation` increases when the spec changes and `observedGeneration` in the status says which spec the controller last acted on, which is how users and GitOps tools know a change has been processed. CRDs evolve through versions (`v1alpha1` to `v1`) with a conversion webhook or a schema both versions share; plan that before users depend on the first version.

**When not to write an operator.** If the job is "render some YAML from a few values", a Helm chart or Kustomize does it with less code to run. If it is "provision cloud resources", Crossplane or Terraform already reconcile them ([14.2](../02-platform-engineering/README.md)). Write an operator when the knowledge is operational and ongoing: failover, backups, resizing, upgrades of a stateful system, the way CloudNativePG runs PostgreSQL.

### eBPF in the cluster

eBPF lets verified programs run safely inside the Linux kernel at hooks such as network packets, system calls and function entry. In Kubernetes it powers:

- **Networking**: Cilium replaces kube-proxy and iptables with eBPF maps, gives identity-aware network policies and fast service load balancing.
- **Observability**: Hubble flow logs, continuous profiling ([14.3](../03-high-performance-backend/README.md)), and auto-instrumentation without code changes.
- **Security**: runtime detection and enforcement with Falco or Tetragon, such as alerting when a container spawns a shell or writes to a sensitive path.

## In practice

The heart of a Kubebuilder reconciler for a `Tenant` resource that creates a namespace with a quota ([11.4](../../11-kubernetes/04-operating-clusters/README.md)):

```go
func (r *TenantReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
    var t platformv1.Tenant
    if err := r.Get(ctx, req.NamespacedName, &t); err != nil {
        return ctrl.Result{}, client.IgnoreNotFound(err)
    }
    ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "team-" + t.Name}}
    if _, err := controllerutil.CreateOrUpdate(ctx, r.Client, ns, func() error {
        ns.Labels = map[string]string{"tenant": t.Name}
        return controllerutil.SetControllerReference(&t, ns, r.Scheme)
    }); err != nil {
        return ctrl.Result{}, err // requeued with back-off
    }
    // ...same pattern for ResourceQuota, RoleBindings and NetworkPolicies
    meta.SetStatusCondition(&t.Status.Conditions, metav1.Condition{
        Type: "Ready", Status: metav1.ConditionTrue, Reason: "Reconciled",
        ObservedGeneration: t.Generation,
    })
    return ctrl.Result{}, r.Status().Update(ctx, &t)
}
```

`CreateOrUpdate` makes the loop idempotent, and the controller reference means deleting the Tenant garbage-collects its namespace.

**Debugging the control plane.** `kubectl get --raw /metrics` and `/readyz?verbose` on the API server, `kubectl events --for pod/x`, API server audit logs (who changed this object?), `etcdctl endpoint status --write-out=table` for member health and database size, and `kubectl debug node/<name> -it --image=busybox` for a shell on a node without SSH.

## Production checklist

- [ ] etcd has fast storage, regular snapshots, compaction and defragmentation, and its latency is monitored.
- [ ] API server request latency, admission webhook latency and error rates are on a dashboard.
- [ ] Admission webhooks have timeouts and failure policies chosen deliberately, and are highly available.
- [ ] Custom controllers are idempotent, use owner references and finalizers correctly, and expose metrics.
- [ ] eBPF-based tools are tested against the node kernel versions in use.
- [ ] etcd runs three or five members on dedicated SSDs, alerts on WAL fsync latency, leader changes and database size against its quota, and its restore has been rehearsed.
- [ ] Simple admission rules use ValidatingAdmissionPolicy; every webhook has a short timeout, excludes system namespaces and has a deliberate failure policy.
- [ ] Heavy in-house controllers have their own API Priority and Fairness FlowSchema, and rejected requests are monitored.
- [ ] Every workload sets requests close to real use and a memory limit; critical pods have a priority class; QoS classes are deliberate.
- [ ] Controllers run with leader election, treat 409 conflicts as routine, update status with `observedGeneration`, and plan CRD version conversion.

## Common mistakes

- **Edge-triggered controllers.** Missing one event leaves the world unreconciled forever.
- **Webhooks that fail closed and go down.** A dead validating webhook can block every deployment.
- **Finalizers that never clear.** Objects hang in Terminating; always handle the clean-up path.
- **etcd on slow shared disks.** Leader elections flap and the API server slows.
- **Ignoring etcd's size quota.** The database fills, the alarm fires, and the cluster turns read-only. Defragment after compaction and keep large or chatty objects (Events, big ConfigMaps) under control.
- **Treating 409 Conflict as a failure.** Optimistic concurrency is working as designed; re-read and retry.
- **Scheduling on limits, sizing on hope.** The scheduler uses requests. Requests far below use cause node pressure and evictions; far above use waste the cluster.
- **CPU limits on latency-sensitive services by default.** Throttling adds tail latency even on idle nodes. Measure with and without.
- **Writing an operator for what a chart can render.** You now own a controller's bugs, upgrades and on-call. Use Helm, Kustomize or Crossplane unless the knowledge is operational.

## Summary

- Kubernetes is control loops around a watched, versioned store behind the API server.
- Objects carry a resourceVersion: updates use optimistic concurrency (409 means re-read), clients list then watch, and server-side apply tracks field ownership. API Priority and Fairness keeps one client from starving the rest; ValidatingAdmissionPolicy evaluates CEL rules without webhooks.
- etcd: 3 or 5 members, fast disks, fsync latency and size quota alerts, defragmentation, rehearsed restores.
- The scheduler filters, scores and binds on requests; QoS classes decide eviction order; DRA allocates devices.
- Services are rewritten to pod addresses by kube-proxy (iptables or nftables) or by Cilium's eBPF maps; meshes come as sidecars, per-node proxies or eBPF.
- Operators extend it with CRDs and idempotent reconcilers built from informers, rate-limited queues, leader election, finalizers and status conditions; write one only for ongoing operational knowledge.
- eBPF brings fast networking, deep observability and runtime security into the kernel.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Michael Hausenblas and Stefan Schimanski, *Programming Kubernetes* (O'Reilly, 2019).
- Brendan Burns, Joe Beda, Kelsey Hightower and Lachlan Evenson, *Kubernetes: Up and Running*, 3rd ed. (O'Reilly, 2022). The objects and their behaviour, from Kubernetes' creators.
- Jason Dobies and Joshua Wood, *Kubernetes Operators* (O'Reilly, 2020). When an operator is the right tool, and how to build and ship one.
- Liz Rice, *Learning eBPF* (O'Reilly, 2023).
- [The Kubebuilder book](https://book.kubebuilder.io/).

### Watch

- Liz Rice, [A beginner's guide to eBPF](https://gotopia.tech/sessions/1688/a-beginners-guide-to-ebpf) (GOTO).
- Burr Sutter and Josh Wood, [Crafting Kubernetes operators](https://developers.redhat.com/videos/crafting-kubernetes-operators-devnation-tech-talk) (DevNation Tech Talk).

### Reference

- Kubernetes documentation: [API Priority and Fairness](https://kubernetes.io/docs/concepts/cluster-administration/flow-control/), [Validating Admission Policy](https://kubernetes.io/docs/reference/access-authn-authz/validating-admission-policy/), [Server-Side Apply](https://kubernetes.io/docs/reference/using-api/server-side-apply/), [Pod QoS classes](https://kubernetes.io/docs/concepts/workloads/pods/pod-qos/), [Node-pressure eviction](https://kubernetes.io/docs/concepts/scheduling-eviction/node-pressure-eviction/), [Dynamic Resource Allocation](https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/).
- etcd documentation: [Hardware recommendations](https://etcd.io/docs/v3.5/op-guide/hardware/) and [Maintenance](https://etcd.io/docs/v3.5/op-guide/maintenance/) (compaction, defragmentation, space quota).
- [Kubernetes components](https://kubernetes.io/docs/concepts/overview/components/), [Operator pattern](https://kubernetes.io/docs/concepts/extend-kubernetes/operator/), [Cilium](https://docs.cilium.io/), [Tetragon](https://tetragon.io/docs/), [ebpf.io](https://ebpf.io/).
