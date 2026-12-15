# Exercises: 7.6 API gateways, service discovery and service mesh

1. **Easy: draw the edge.** Draw the request path for a mobile client placing an order: DNS, CDN, load balancer, gateway, services. Mark where TLS terminates, where the token is validated and where rate limits apply.
2. **Medium: a gateway.** In a kind cluster, install a Gateway API implementation (for example Envoy Gateway). Route `/orders` and `/products` to two services, add a rate limit per client, and terminate TLS with a self-signed certificate.
3. **Hard: a mesh, measured.** Install Linkerd or Istio in the cluster. Turn on mTLS, then measure added latency at p50 and p99 between two services, and proxy CPU and memory. Write a one-page recommendation for whether your system should run a mesh.
