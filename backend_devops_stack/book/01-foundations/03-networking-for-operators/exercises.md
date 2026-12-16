# Exercises: 1.3 Networking for operators: load balancers, proxies, firewalls, CDNs

1. **Easy: client IP.** Put NGINX or Caddy in front of the orders service and log the client IP correctly. Then send a request with a forged `X-Forwarded-For` and make sure your app does not trust it.
2. **Medium: reproduce the 502.** Set the app server's keep-alive idle timeout below the proxy's upstream keep-alive timeout, send sparse requests for a few minutes, and catch the 502s. Fix the configuration and confirm they stop.
3. **Medium: algorithms.** Run three backends, one of them artificially slow on 20% of requests. Load-test through Envoy or HAProxy with round robin and then least requests. Compare p99 latency.
4. **Hard: a CDN-style cache.** Put a caching proxy (NGINX `proxy_cache` or Varnish) in front of `GET /products` with a 30 s TTL and stale-while-revalidate. Measure origin requests per second under load, and verify that `Cache-Control: private` responses are never cached.
