# 14.8 Observability engineering: collectors and cardinality

> Track: **Deep** · Time: ~20 min · Prerequisites: [12.1 Observability: logs, metrics, traces](../../12-operations/01-observability/README.md), [12.6 Cloud cost and FinOps](../../12-operations/06-cost-and-finops/README.md)
>
> You will be able to: design a telemetry pipeline with OpenTelemetry collectors in agent and gateway tiers, control metric cardinality and telemetry cost, sample traces intelligently, and run the observability platform itself reliably.

## Why this matters

At small scale, observability is "install an agent and look at dashboards". At large scale it is a data platform of its own: billions of spans and log lines a day, metric series that explode when someone adds a user id label, a bill that can rival compute, and a pipeline that must keep working during the very incidents it is needed for. Observability engineers build and run that platform and teach teams to instrument well.

## The essentials

### The telemetry pipeline

```mermaid
flowchart LR
  subgraph Node[Each node]
    App[Services with OTel SDKs<br/>and auto-instrumentation]:::service -->|"OTLP"| Agent[Collector agent:<br/>host metrics, k8s attributes,<br/>batching]:::infra
    Logs[Container logs]:::note -->|"filelog receiver"| Agent
  end
  Agent -->|"OTLP with retry<br/>and persistent queue"| GW[Collector gateway pool:<br/>tail sampling, redaction,<br/>routing, cardinality limits]:::infra
  GW -->|"metrics"| M[(Prometheus-compatible store)]:::data
  GW -->|"traces"| T[(Trace store)]:::data
  GW -->|"logs"| L[(Log store, tiered retention)]:::data
  GW -.->|"backend down:<br/>queue on disk, then drop<br/>with drop metrics"| Q[Back-pressure]:::risk
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Agents collect and enrich close to the source; a gateway pool centralises sampling, redaction and routing, so backends can change without touching services.*

- **OpenTelemetry Collector**: receivers, processors (batch, memory limiter, k8sattributes, filter, transform, redaction, tail sampling) and exporters, assembled into pipelines.
- **Agent plus gateway**: agents (DaemonSet) stay light; gateways scale horizontally. Tail sampling needs all spans of a trace on one gateway, so route by trace id (load-balancing exporter).
- **Semantic conventions**: standard attribute names (`http.request.method`, `service.name`, `k8s.pod.name`) make data queryable across teams.
- **Vendor neutrality**: OTLP in, any backend out; switching vendors becomes a config change.

### Cardinality

A metric's cost grows with the number of unique label combinations (series). `http_requests_total{route, method, status}` might be 2,000 series; adding `user_id` makes it millions.

- Keep unbounded values (user ids, request ids, full URLs, error messages) **out of metric labels**; put them on spans and structured log events instead.
- Use route templates (`/orders/{id}`), not raw paths.
- Enforce limits: per-metric series limits in the store, collector processors that drop or aggregate labels, and a cardinality dashboard per team.
- High-cardinality questions ("which customer is slow?") are answered by traces and wide events, the approach *Observability Engineering* argues for.

### Sampling and cost

- **Head sampling** (decide at the start, for example 10 percent) is cheap but can miss rare errors.
- **Tail sampling** (decide after the trace completes) keeps all errors and slow traces plus a small share of normal ones.
- **Logs**: drop debug in production, sample noisy info logs, tier retention (hot for 7 days, cheap storage for 90).
- **Showback**: attribute telemetry volume and cost to teams, as with cloud cost ([12.6](../../12-operations/06-cost-and-finops/README.md)).

### Reliability of the pipeline

Run the collectors with memory limiters, persistent queues, horizontal autoscaling and their own metrics (`otelcol_exporter_send_failed_*`, queue size, dropped items). Monitor the monitoring from outside: a separate minimal alerting path for when the main platform is down.

## In practice

A gateway collector with memory limits, redaction and tail sampling:

```yaml
receivers:
  otlp:
    protocols: { grpc: {}, http: {} }
processors:
  memory_limiter: { check_interval: 1s, limit_percentage: 80, spike_limit_percentage: 20 }
  redaction:
    allow_all_keys: true
    blocked_values: ["[0-9]{13,16}"]          # card-like numbers
  tail_sampling:
    decision_wait: 10s
    policies:
      - { name: errors, type: status_code, status_code: { status_codes: [ERROR] } }
      - { name: slow,   type: latency,     latency: { threshold_ms: 500 } }
      - { name: base,   type: probabilistic, probabilistic: { sampling_percentage: 5 } }
  batch: {}
exporters:
  otlphttp/traces: { endpoint: https://traces.internal.example.com }
service:
  pipelines:
    traces:
      receivers: [otlp]
      processors: [memory_limiter, redaction, tail_sampling, batch]
      exporters: [otlphttp/traces]
```

Keep `memory_limiter` first and `batch` last, as the collector documentation recommends.

## Production checklist

- [ ] Services emit OTLP with semantic conventions and `service.name`, version and environment.
- [ ] Collectors run as agents and an autoscaled gateway with memory limits and persistent queues.
- [ ] Metric cardinality is limited and visible per team; unbounded values stay out of labels.
- [ ] Traces are tail-sampled to keep errors and slow requests.
- [ ] Sensitive data is redacted in the pipeline.
- [ ] Telemetry cost is attributed to teams and the pipeline's own health is alerted on separately.

## Common mistakes

- **User ids in metric labels.** The metrics store falls over or the bill explodes.
- **Direct export from every service to a vendor.** Changing backends or adding redaction means redeploying everything.
- **Head sampling only.** The one failing request you need was dropped.
- **No limits on the collector.** It runs out of memory exactly during a traffic spike.

## Summary

- An agent plus gateway collector pipeline decouples services from backends.
- Control cardinality: bounded labels on metrics, rich detail on traces and events.
- Tail sampling, log tiering and showback keep cost sane.
- The observability pipeline needs its own SLOs and out-of-band monitoring.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Charity Majors, Liz Fong-Jones and George Miranda, *Observability Engineering*, 2nd edition (O'Reilly).
- [OpenTelemetry Collector documentation](https://opentelemetry.io/docs/collector/) and [semantic conventions](https://opentelemetry.io/docs/specs/semconv/).

### Watch

- [Reliable OpenTelemetry at Scale: No Queue, No Problem](https://www.usenix.org/conference/srecon26americas/presentation/li) (SREcon26 Americas).

### Reference

- [Collector contrib processors](https://github.com/open-telemetry/opentelemetry-collector-contrib/tree/main/processor), including tail sampling and redaction.
- [Prometheus naming and label practices](https://prometheus.io/docs/practices/naming/).
