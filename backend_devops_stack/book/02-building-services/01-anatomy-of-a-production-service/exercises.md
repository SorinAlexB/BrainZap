# Exercises: 2.1 Anatomy of a production service

1. **Easy: config.** Move every setting of the orders service (port, database URL, pool size, log level) to environment variables. Make the service exit with a clear message when a required one is missing.
2. **Easy: probes.** Add `/healthz` (liveness) and `/readyz` (readiness). Readiness is false during startup and after SIGTERM. Write down what each must not check, and why.
3. **Medium: zero-downtime restart.** Run two instances behind a local proxy (for example nginx or Caddy). Send steady load with a tool such as `hey` or `k6` while you restart one instance. Make the error count zero.
4. **Medium: structured logs.** Switch to JSON logs with timestamp, level, service, version and request ID. Propagate the request ID in a response header. Find all lines for one request with `jq`.
