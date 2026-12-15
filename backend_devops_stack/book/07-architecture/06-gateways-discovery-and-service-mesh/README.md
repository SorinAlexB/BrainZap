# 7.6 API gateways, service discovery and service mesh

> Track: **Deep** · Time: ~20 min · Prerequisites: [7.8 Resilience](../08-resilience-patterns/README.md)
>
> You will be able to: explain what an API gateway, a backend-for-frontend, service discovery and a service mesh each do, and decide which ones a system needs.

## Why this matters

As the number of services grows, every one of them needs the same cross-cutting machinery: TLS, authentication, rate limiting, retries, timeouts, metrics, finding the other services. Implementing these in every service and language is slow and inconsistent. Gateways and meshes move them into infrastructure. They also add moving parts, latency and a new thing that can break, so adopt them for a reason.

## The essentials

### API gateway

A gateway is the single entry point for external clients. It typically does:

- routing (`/orders/*` to the orders service), and the strangler-fig routing of chapter 7.3;
- TLS termination, authentication (validating tokens) and coarse authorization;
- rate limiting and quotas per client;
- request and response transformation, API versioning, and sometimes aggregation;
- metrics, logs and tracing at the edge.

Examples: cloud API gateways (AWS API Gateway, Google Cloud API Gateway, Azure API Management), Kong, Envoy-based gateways, and in Kubernetes, implementations of the Gateway API (chapter 11.3). Keep business logic out of the gateway; it becomes a shared bottleneck that every team must change.

### Backend for frontend (BFF)

A BFF is a small backend dedicated to one client type (web, iOS, partner API). It aggregates calls to internal services and shapes responses for that client, and it is owned by the team that owns the client. For browser apps it is also a good place to keep OAuth tokens server-side and give the browser only an HttpOnly session cookie (chapter 6.2).

### Service discovery

Instances come and go (autoscaling, deploys, failures), so callers need to find current healthy addresses.

| Approach | How | Examples |
| --- | --- | --- |
| DNS-based | A stable name resolves to current instances or a virtual IP | Kubernetes Services, cloud internal load balancers |
| Registry + client-side balancing | Instances register; clients query and balance | Consul, Eureka, gRPC with xDS |
| Platform-provided | The orchestrator wires it up | Kubernetes, ECS service discovery |

On Kubernetes, a Service gives you a stable DNS name and virtual IP out of the box; most teams need nothing more.

### Service mesh

A service mesh puts a proxy next to every service instance (a sidecar, usually Envoy, or in newer designs a per-node proxy as in Istio's ambient mode) and manages all service-to-service traffic through a control plane. It gives you, without code changes:

- **mTLS between all services**, with automatic certificate issuance and rotation, and identity-based authorization policies;
- **traffic management**: retries, timeouts, circuit breaking, canary splits by percentage or header;
- **uniform telemetry**: request rate, errors and latency for every hop, and trace propagation support.

```mermaid
flowchart LR
  subgraph PodA["Pod A"]
    A[orders]:::service -->|"plain HTTP on localhost"| PA[proxy]:::infra
  end
  subgraph PodB["Pod B"]
    PB[proxy]:::infra -->|"plain HTTP on localhost"| B[payments]:::service
  end
  PA -->|"mTLS, retries, metrics"| PB
  CP[Control plane]:::infra -.->|"config and certificates"| PA
  CP -.->|"config and certificates"| PB
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
```

*Each workload talks to a local proxy; the proxies encrypt, retry and measure traffic between them, configured by the control plane.*

Costs: extra latency per hop (usually around a millisecond or less), memory and CPU for proxies, operational complexity, and another critical system to upgrade. Common choices: Istio, Linkerd, Cilium service mesh.

### Do you need one?

- A handful of services in one language: a shared library with timeouts, retries and metrics, plus Kubernetes Services, is enough.
- Many services, several languages, and a requirement for mTLS everywhere or zero-trust networking: a mesh starts to pay off.
- External clients with different needs: a gateway at the edge; BFFs if client teams want autonomy.

## Production checklist

- [ ] One documented entry point for external traffic, with TLS, authentication and rate limiting.
- [ ] No business logic in the gateway.
- [ ] Service discovery uses the platform's mechanism; no hard-coded instance addresses.
- [ ] If a mesh is used: mTLS is in strict mode, retry and timeout policies are reviewed (and not duplicated in application code), and the mesh itself is monitored and upgraded on a schedule.
- [ ] The decision to adopt (or not adopt) a mesh is written down with its reasons.

## Common mistakes

- **Business logic in the gateway.** Every feature needs a gateway change and a central team.
- **Retries in both the mesh and the application.** Retry storms (chapter 7.8).
- **A mesh as the first step.** Adopted for "best practice" before there is a problem it solves.
- **Trusting the internal network.** Without mTLS or other authentication, anything inside can call anything.

## Summary

- An API gateway is the external front door: routing, TLS, authentication, rate limits.
- A BFF is a client-specific backend owned by the client team.
- Service discovery maps stable names to changing instances; Kubernetes Services cover most needs.
- A service mesh moves mTLS, traffic policy and telemetry into proxies managed by a control plane.
- Adopt each when its problem is real; meshes cost latency, resources and operational effort.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Sam Newman, *Building Microservices*, 2nd ed. (O'Reilly, 2021), chapters on communication and security (gateways, meshes, BFF).
- Phil Calçado, [The Back-end for Front-end Pattern (BFF)](https://philcalcado.com/2015/09/18/the_back_end_for_front_end_pattern_bff.html) (2015), from SoundCloud, where the pattern was named.
- Buoyant, [What is a service mesh?](https://buoyant.io/what-is-a-service-mesh/): an explainer from the company that created Linkerd.

### Watch

- [CNCF YouTube channel](https://www.youtube.com/@cncf): Istio, Linkerd, Envoy and Gateway API talks from KubeCon.

### Reference

- [Envoy proxy documentation](https://www.envoyproxy.io/docs/envoy/latest/).
- [Istio documentation](https://istio.io/latest/docs/) and [Linkerd documentation](https://linkerd.io/docs/).
- Kubernetes, [Service](https://kubernetes.io/docs/concepts/services-networking/service/) and [Gateway API](https://gateway-api.sigs.k8s.io/).
