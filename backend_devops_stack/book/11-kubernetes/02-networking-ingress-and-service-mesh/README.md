# 11.2 Kubernetes networking, ingress and service mesh

> Track: **Core** · Time: ~20 min · Prerequisites: [11.1 Kubernetes essentials](../01-kubernetes-essentials/README.md), [1.3 Networking for operators](../../01-foundations/03-networking-for-operators/README.md)
>
> You will be able to: explain how pods, Services and DNS fit together, route external traffic with the Gateway API, restrict traffic with NetworkPolicies, decide whether you need a service mesh, and debug the usual "cannot connect" problems.

## Why this matters

Most Kubernetes incidents that are not about resources are about networking: a Service that selects no pods, a probe on the wrong port, DNS timeouts, a NetworkPolicy that blocks the database, a load balancer that drops long connections. The model is simple once seen as layers, and debugging becomes a matter of checking each layer in order.

## The essentials

### The model in four rules

1. Every pod gets its own IP, and every pod can reach every other pod without NAT (unless policies say otherwise). A **CNI plugin** (Cilium, Calico, the cloud's VPC CNI and others) implements this.
2. Pods are ephemeral, so a **Service** gives a stable virtual IP and DNS name in front of the pods matched by its label selector. kube-proxy (iptables or IPVS) or an eBPF data plane such as Cilium load-balances connections to the ready endpoints.
3. **DNS** (CoreDNS) resolves `orders.shop.svc.cluster.local`, or simply `orders` from the same namespace.
4. Traffic from outside enters through a **LoadBalancer** Service or, for HTTP, a **Gateway** (or the older Ingress) that routes by host and path.

```mermaid
flowchart LR
  User[User]:::client -->|"HTTPS shop.example.com"| LB[Cloud load balancer]:::infra
  subgraph Cluster["Kubernetes cluster"]
    GW["Gateway<br/>(owned by platform team)"]:::infra
    RT["HTTPRoute /api, 90/10 split<br/>(owned by app team)"]:::service
    SvcA["Service orders-v1<br/>ClusterIP"]:::service
    SvcB["Service orders-v2<br/>ClusterIP"]:::service
    P1[orders-v1 pods]:::service
    P2[orders-v2 pods]:::service
    DNS[(CoreDNS)]:::data
    DB[("postgres Service<br/>namespace data")]:::data
  end
  LB -->|"TLS terminated or passed"| GW
  GW -->|"matches"| RT
  RT -->|"90%"| SvcA
  RT -->|"10%"| SvcB
  SvcA -->|"ready endpoints only"| P1
  SvcB -->|"ready endpoints only"| P2
  P1 -->|"lookup postgres.data"| DNS
  P1 -->|"TCP 5432, allowed by NetworkPolicy"| DB
  P2 -.->|"blocked: no policy allows"| X[Other namespaces]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Traffic flows load balancer, Gateway, route, Service, ready pods; NetworkPolicies decide which pod-to-pod paths are allowed.*

### Service types

| Type | Use |
| --- | --- |
| ClusterIP (default) | Internal traffic between workloads |
| Headless (`clusterIP: None`) | DNS returns pod IPs directly; StatefulSets and client-side balancing |
| NodePort | Exposes a port on every node; mostly a building block |
| LoadBalancer | Asks the cloud for an external (or internal) load balancer; good for non-HTTP |
| ExternalName | A DNS alias to something outside the cluster |

Only pods that pass their **readiness probe** receive traffic, which is why probes matter for zero-downtime deploys ([11.1](../01-kubernetes-essentials/README.md)).

### The Gateway API

The Gateway API is the successor to Ingress: a `GatewayClass` (which implementation), a `Gateway` (listeners, ports, TLS certificates; owned by the platform team) and routes (`HTTPRoute`, `GRPCRoute`; owned by app teams) that attach to it. It supports header matching, weighted traffic splits for canaries, redirects and cross-namespace delegation with explicit permission. Ingress still works but is frozen, and the popular ingress-nginx controller has been retired, so new setups should start with a Gateway API implementation ([11.3](../03-kubernetes-in-production-and-gitops/README.md)). Certificates are usually issued automatically by cert-manager.

### NetworkPolicies

By default every pod can talk to every pod. NetworkPolicies, enforced by the CNI, restrict that: start each namespace with **default deny** for ingress (and egress where practical), then allow specific paths by pod and namespace labels and ports. Remember to allow DNS egress to CoreDNS, or everything breaks in confusing ways. Some CNIs (Cilium, Calico) add richer policies, such as by DNS name or HTTP path.

### Service mesh: when and which

A service mesh adds a data plane between services that provides mutual TLS, retries and timeouts, traffic shifting and per-request metrics, without changing application code. Implementations: Istio (sidecar or the sidecar-less **ambient** mode), Linkerd (lightweight, Rust proxies), and Cilium's eBPF-based mesh features.

You probably need one when you have many services and need workload identity with mTLS everywhere, uniform golden-signal metrics, or fine-grained traffic control. You probably do not when you run a handful of services: the Gateway API, NetworkPolicies, good client libraries and OpenTelemetry cover most needs with fewer moving parts ([7.6](../../07-architecture/06-gateways-discovery-and-service-mesh/README.md)).

## In practice

A canary route and a default-deny namespace with explicit allows:

```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata: { name: orders, namespace: shop }
spec:
  parentRefs: [{ name: public, namespace: infra }]
  hostnames: ["shop.example.com"]
  rules:
    - matches: [{ path: { type: PathPrefix, value: /api } }]
      backendRefs:
        - { name: orders-v1, port: 8080, weight: 90 }
        - { name: orders-v2, port: 8080, weight: 10 }
---
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: { name: default-deny, namespace: shop }
spec: { podSelector: {}, policyTypes: [Ingress, Egress] }
---
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: { name: orders-egress, namespace: shop }
spec:
  podSelector: { matchLabels: { app: orders } }
  policyTypes: [Egress]
  egress:
    - to: [{ namespaceSelector: { matchLabels: { kubernetes.io/metadata.name: kube-system } },
             podSelector: { matchLabels: { k8s-app: kube-dns } } }]
      ports: [{ port: 53, protocol: UDP }, { port: 53, protocol: TCP }]
    - to: [{ namespaceSelector: { matchLabels: { kubernetes.io/metadata.name: data } },
             podSelector: { matchLabels: { app: postgres } } }]
      ports: [{ port: 5432 }]
```

You also need an ingress policy allowing the Gateway's namespace to reach `orders` on 8080.

Debugging, layer by layer:

```bash
kubectl get endpointslices -n shop -l kubernetes.io/service-name=orders-v1   # any ready endpoints?
kubectl run tmp -n shop --rm -it --image=nicolaka/netshoot -- bash          # then: dig orders-v1, curl orders-v1:8080/healthz
kubectl describe httproute orders -n shop                                    # Accepted and ResolvedRefs conditions
kubectl get networkpolicy -n shop                                            # is something denying it?
```

## Production checklist

- [ ] Every Service selects the intended pods and has ready endpoints; probes use the right ports.
- [ ] External HTTP traffic enters through a Gateway API implementation with automated certificates.
- [ ] Each namespace starts from default deny with explicit allows, including DNS.
- [ ] Load balancer and Gateway timeouts suit long requests, WebSockets and streaming.
- [ ] A service mesh is adopted only with a clear need, and its upgrade path is owned.

## Common mistakes

- **Selector typos.** The Service has no endpoints and every call fails with connection refused.
- **Forgetting DNS in egress policies.** Everything times out on name resolution.
- **Starting new clusters on retired ingress controllers.** Plan on the Gateway API.
- **A mesh for three services.** You add proxies, certificates and upgrades without a problem to solve.
- **Assuming pod IPs are stable.** Always go through Services or DNS.

## Summary

- Pods get IPs from the CNI; Services give stable names and balance across ready pods; CoreDNS resolves them.
- The Gateway API routes external traffic with clear ownership and traffic splitting.
- NetworkPolicies turn the flat network into default deny with explicit paths.
- Service meshes add mTLS, telemetry and traffic control at a real operational cost.
- Debug in order: endpoints, DNS, connectivity from a debug pod, routes, policies.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- James Strong and Vallery Lancey, *Networking and Kubernetes: A Layered Approach* (O'Reilly, 2021).
- Kubernetes documentation, [Services, load balancing and networking](https://kubernetes.io/docs/concepts/services-networking/).
- [Gateway API documentation](https://gateway-api.sigs.k8s.io/).

### Watch

- Matt Turner, [Life of a packet through Istio](https://infoq.com/presentations/life-packet-istio) (InfoQ).

### Reference

- [Cilium](https://cilium.io/), [Calico](https://docs.tigera.io/calico/latest/about/), [Istio](https://istio.io/), [Linkerd](https://linkerd.io/), [cert-manager](https://cert-manager.io/).
- [Network policy editor and tutorials](https://editor.networkpolicy.io/) by Isovalent.
