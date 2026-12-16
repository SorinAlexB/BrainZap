# 14.6 Kubernetes internals: control plane, operators, eBPF

> Track: **Deep** · Time: ~20 min · Prerequisites: [11.4 Operating clusters: upgrades, autoscaling, tenancy](../../11-kubernetes/04-operating-clusters/README.md), [11.5 Kubernetes and container security](../../11-kubernetes/05-kubernetes-security/README.md)
>
> You will be able to: trace what happens inside the control plane when you apply a manifest, write a controller that reconciles a custom resource, and explain how eBPF powers modern networking, observability and security in clusters.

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

### Extending Kubernetes: CRDs and operators

A **CustomResourceDefinition** adds a new resource type; an **operator** is a controller that reconciles it, encoding operational knowledge (for example creating a database with backups and failover from one `PostgresCluster` object; CloudNativePG and others do this).

Controller rules:

- **Level-triggered, idempotent reconcile**: given the current object, converge; do not rely on seeing every event.
- **Owner references** for garbage collection of children; **finalizers** for clean-up of external resources.
- **Status and conditions** report progress; use `observedGeneration`.
- **Requeue with back-off** on errors; never block.
- Frameworks: **Kubebuilder** and controller-runtime (Go), Operator SDK, and kopf (Python).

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

## Production checklist

- [ ] etcd has fast storage, regular snapshots, compaction and defragmentation, and its latency is monitored.
- [ ] API server request latency, admission webhook latency and error rates are on a dashboard.
- [ ] Admission webhooks have timeouts and failure policies chosen deliberately, and are highly available.
- [ ] Custom controllers are idempotent, use owner references and finalizers correctly, and expose metrics.
- [ ] eBPF-based tools are tested against the node kernel versions in use.

## Common mistakes

- **Edge-triggered controllers.** Missing one event leaves the world unreconciled forever.
- **Webhooks that fail closed and go down.** A dead validating webhook can block every deployment.
- **Finalizers that never clear.** Objects hang in Terminating; always handle the clean-up path.
- **etcd on slow shared disks.** Leader elections flap and the API server slows.

## Summary

- Kubernetes is control loops around a watched, versioned store behind the API server.
- Operators extend it with CRDs and idempotent reconcilers.
- eBPF brings fast networking, deep observability and runtime security into the kernel.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Michael Hausenblas and Stefan Schimanski, *Programming Kubernetes* (O'Reilly, 2019).
- Liz Rice, *Learning eBPF* (O'Reilly, 2023).
- [The Kubebuilder book](https://book.kubebuilder.io/).

### Watch

- Liz Rice, [A beginner's guide to eBPF](https://gotopia.tech/sessions/1688/a-beginners-guide-to-ebpf) (GOTO).
- Burr Sutter and Josh Wood, [Crafting Kubernetes operators](https://developers.redhat.com/videos/crafting-kubernetes-operators-devnation-tech-talk) (DevNation Tech Talk).

### Reference

- [Kubernetes components](https://kubernetes.io/docs/concepts/overview/components/), [Operator pattern](https://kubernetes.io/docs/concepts/extend-kubernetes/operator/), [Cilium](https://docs.cilium.io/), [Tetragon](https://tetragon.io/docs/), [ebpf.io](https://ebpf.io/).
