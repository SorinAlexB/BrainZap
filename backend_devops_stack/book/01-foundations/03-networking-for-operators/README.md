# 1.3 Networking for operators: load balancers, proxies, firewalls, CDNs

> Track: **Core** · Time: ~20 min · Prerequisites: [1.1 How the web works](../01-how-the-web-works/README.md), [10.1 Cloud fundamentals](../../10-cloud-and-infrastructure/01-cloud-fundamentals/README.md)
>
> You will be able to: choose between layer-4 and layer-7 load balancing, pick a balancing algorithm, configure health checks, timeouts and connection draining, use a reverse proxy correctly, and put a CDN in front of a service.

## Why this matters

Everything a user sends passes through load balancers and proxies before it reaches your code, and they make decisions that look like application bugs: a 502 from an idle-timeout mismatch, the wrong client IP in your logs, uneven load from long-lived connections, a CDN serving stale or personalised content. Knowing what the edge does is how you tell an application problem from an infrastructure one.

## The essentials

### Layer 4 versus layer 7

```mermaid
flowchart LR
  C[Clients]:::client -->|"TCP or UDP"| L4["Layer 4 balancer<br/>sees IPs and ports"]:::infra
  C -->|"HTTPS"| L7["Layer 7 balancer or proxy<br/>sees host, path, headers"]:::infra
  L4 -->|"whole connection pinned<br/>to one backend"| B1[Backend pool]:::service
  L7 -->|"/api/* per request"| B2[API pool]:::service
  L7 -->|"/static/*"| B3[Static or CDN origin]:::service
  L4 -.->|"long-lived gRPC connection:<br/>uneven load"| Risk[One hot backend]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Layer 4 balances connections and works for any protocol; layer 7 understands HTTP, so it can route and balance each request.*

| | Layer 4 (transport) | Layer 7 (application) |
| --- | --- | --- |
| Sees | IP addresses and ports, TCP/UDP | HTTP: host, path, headers, cookies |
| Balances | Connections | Requests |
| Can do | Very high throughput, any protocol, pass TLS through | Path and host routing, TLS termination, retries, header rewriting, HTTP/2 and gRPC per-request balancing, WAF |
| Examples | AWS NLB, Google Cloud network load balancer, IPVS | AWS ALB, Google Cloud Application Load Balancer, Envoy, NGINX, HAProxy, Traefik, Caddy |

Use layer 7 for HTTP and gRPC services; layer 4 for non-HTTP protocols or when you need raw throughput or TLS passthrough.

### Algorithms

- **Round robin**: simple; fine when requests are similar and backends equal.
- **Least connections / least outstanding requests**: better when request costs vary.
- **Power of two random choices**: pick two backends at random, send to the less loaded; near-optimal and cheap, used by Envoy and others.
- **Consistent hashing**: the same key (user ID, cache key) goes to the same backend, and few keys move when backends change; useful for caches and sticky routing.

Avoid sticky sessions for stateless services; they make load uneven and failover lossy.

### Health checks and draining

The load balancer polls each backend's readiness endpoint and stops sending traffic to failing ones. Tune interval and thresholds: too sensitive and one slow response ejects a healthy host; too lax and users hit dead ones for long. **Connection draining** (deregistration delay) lets in-flight requests finish when a backend is removed; align it with the application's shutdown sequence (chapter 3.1).

### Timeouts, the classic 502

Every hop has idle and request timeouts: client, CDN, load balancer, reverse proxy, application server. If the load balancer keeps idle keep-alive connections open longer than the application server does, the server may close a connection just as the load balancer sends a request on it, and the user gets a 502. Rule: **each upstream's keep-alive idle timeout must be longer than the downstream proxy's**. Request timeouts should shrink as you go deeper.

### Reverse proxies

A reverse proxy (NGINX, Envoy, HAProxy, Caddy, Traefik) sits in front of application servers: TLS termination, compression, static files, request buffering (protecting slow-client-sensitive app servers), rate limiting and routing. Behind a proxy the application sees the proxy's IP, so it must read the client IP from `X-Forwarded-For` (or the standard `Forwarded` header, RFC 7239), and **only trust those headers from known proxies**; otherwise clients can spoof their IP and bypass IP-based rate limits.

### CDNs

A content delivery network caches responses at edge locations close to users, and also terminates TLS near them, absorbs traffic spikes and DDoS attacks, and often provides a web application firewall (WAF).

- Static assets with versioned names: cache for a year at the edge (chapter 3.4).
- Public API responses: short TTLs with `stale-while-revalidate` can absorb huge read spikes.
- Personalised responses: `private` or `no-store`, or vary carefully.
- **Cache key** design matters: include only the query parameters and headers that change the response, or the hit ratio collapses.
- **Purge** or version content when it changes; lock the origin so only the CDN can reach it.

### Global traffic

For multi-region services, steer users to the nearest healthy region with DNS-based geo or latency routing (low TTLs), or with anycast load balancers where one IP is announced from many locations (several cloud global load balancers and CDNs work this way).

## In practice

An NGINX reverse proxy in front of the orders service, with sane timeouts:

```nginx
upstream orders {
    server 10.0.1.10:8080;
    server 10.0.2.10:8080;
    keepalive 32;
}
server {
    listen 443 ssl;
    http2 on;
    server_name api.example.com;
    ssl_certificate     /etc/ssl/api.crt;
    ssl_certificate_key /etc/ssl/api.key;

    location / {
        proxy_pass http://orders;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_connect_timeout 2s;
        proxy_read_timeout 10s;
    }
}
```

The application server's keep-alive idle timeout must be longer than NGINX's upstream keep-alive timeout (60 s by default).

## Production checklist

- [ ] HTTP and gRPC traffic uses layer-7 load balancing with per-request balancing.
- [ ] Health checks hit readiness endpoints with tuned thresholds; draining matches the app's shutdown.
- [ ] Keep-alive idle timeouts increase towards the backend; request timeouts decrease.
- [ ] The app trusts `X-Forwarded-For` only from known proxies.
- [ ] TLS terminates at the edge with modern settings; the origin accepts traffic only from the CDN or load balancer.
- [ ] Static assets are served through a CDN with long TTLs and versioned names.
- [ ] CDN cache keys include only what varies the response; personalised content is never cached publicly.

## Common mistakes

- **Mismatched idle timeouts.** Intermittent 502s that no application log explains.
- **Trusting any `X-Forwarded-For`.** Clients set their own IP and bypass limits.
- **Layer-4 balancing for gRPC.** One backend gets everything (chapter 3.3).
- **Sticky sessions to hide server-side state.** Uneven load and lost sessions on failover.
- **An open origin behind a CDN.** Attackers bypass the CDN's WAF and caching.

## Summary

- Layer 4 balances connections; layer 7 balances requests and understands HTTP.
- Least-outstanding-requests or power-of-two-choices beat round robin when request costs vary.
- Health checks plus draining make backend changes invisible to users.
- Align timeouts across hops: idle timeouts grow towards the backend; trust forwarded headers only from your proxies.
- CDNs cache close to users and shield the origin; design cache keys and protect the origin.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Ilya Grigorik, [*High Performance Browser Networking*](https://hpbn.co/) (O'Reilly, 2013), for what happens between users and your edge.
- Google SRE book, chapters 19 [Load Balancing at the Frontend](https://sre.google/sre-book/load-balancing-frontend/) and 20 [Load Balancing in the Datacenter](https://sre.google/sre-book/load-balancing-datacenter/).
- Matt Klein, [Introduction to modern network load balancing and proxying](https://blog.envoyproxy.io/introduction-to-modern-network-load-balancing-and-proxying-a57f6ff80236) (2017), by Envoy's creator.
- Cloudflare Learning Center, [What is a CDN?](https://www.cloudflare.com/learning/cdn/what-is-a-cdn/) and [What is load balancing?](https://www.cloudflare.com/learning/performance/what-is-load-balancing/).

### Watch

- Hussein Nasser, [YouTube channel](https://www.youtube.com/@hnasr): many detailed videos on proxies, load balancers, layer 4 versus layer 7, and timeouts.

### Reference

- [NGINX documentation](https://nginx.org/en/docs/), [HAProxy documentation](https://docs.haproxy.org/), [Envoy documentation](https://www.envoyproxy.io/docs/envoy/latest/).
- RFC 7239 [Forwarded HTTP Extension](https://www.rfc-editor.org/rfc/rfc7239).
- AWS, [Elastic Load Balancing documentation](https://docs.aws.amazon.com/elasticloadbalancing/).
