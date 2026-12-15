# Exercises: 11.2 Kubernetes networking, ingress and service mesh

1. **Easy: break and fix.** In a kind cluster, deploy the orders service, then break the Service selector on purpose. Find the problem using only endpoint slices and a debug pod.
2. **Medium: Gateway API.** Install a Gateway API implementation (for example Envoy Gateway or Cilium), expose the orders API with TLS from cert-manager, and run a 90/10 canary between two versions.
3. **Medium: default deny.** Apply default-deny policies to the `shop` namespace and add the minimum allows (Gateway to orders, orders to Postgres, DNS). Prove that another namespace cannot reach Postgres.
4. **Hard: mesh trial.** Install Linkerd or Istio ambient mode, enable mTLS between orders and payments, and compare latency, resource use and the metrics you gain. Write an ADR on whether to keep it.
