# 14.8 Observability engineering: collectors and cardinality

> Track: **Deep** · Time: ~35 min · Prerequisites: [12.1 Observability: logs, metrics, traces](../../12-operations/01-observability/README.md), [12.6 Cloud cost and FinOps](../../12-operations/06-cost-and-finops/README.md)
>
> You will be able to: design a telemetry pipeline with OpenTelemetry collectors in agent and gateway tiers, instrument services so traces cross queues and logs join traces, correlate metrics, traces, logs and profiles through exemplars and shared attributes, choose metric, log and trace stores, compute and control metric cardinality and telemetry cost, sample traces intelligently, build dashboards that answer questions, and run the observability platform itself reliably.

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

### Instrumenting well

Auto-instrumentation (language agents, or eBPF-based instrumentation such as OpenTelemetry eBPF Instrumentation, formerly Grafana Beyla) gives HTTP, gRPC and database spans for free. What it cannot know is your domain, so add a little by hand where it pays:

- **Attributes that answer questions**: tenant or plan, feature flag variant, order size bucket, cache hit or miss, retry count. These go on spans and wide log events, where high cardinality is fine.
- **Propagate context everywhere**, including through queues and streams: put the W3C `traceparent` header on each message and continue the trace (as a link for batch consumers), or the trace ends at the first queue.
- **One wide event per unit of work** (a *canonical log line*) with dozens of fields beats twenty narrow log lines: it can be filtered and grouped on any field, and correlates with the trace through `trace_id` and `span_id`.
- **Histograms for latency**, never averages, and never averaged percentiles: a p99 cannot be combined across instances, but histogram buckets can be summed and the percentile computed afterwards. Prometheus native histograms and OpenTelemetry exponential histograms pick bucket boundaries automatically at high resolution and low cost (check that your store and versions support them before switching).

### Correlating the signals

```mermaid
flowchart LR
  AL[SLO burn-rate alert on a metric]:::risk -->|"open the latency panel"| HIST[Latency histogram with exemplars]:::service
  HIST -->|"exemplar: trace_id of a slow request"| TR[Trace: which span is slow, on which pod]:::service
  TR -->|"trace_id and span_id in log fields"| LOG[Wide log events for that request]:::data
  TR -->|"same time window and pod"| PROF[Continuous profile: hot functions]:::data
  LOG -->|"pattern across many requests: tenant=acme, flag=new-pricing"| ROOT[Cause and the change that introduced it]:::service
  HIST -.->|"no exemplars or no trace_id in logs"| GAP[Guessing by timestamps across tools]:::risk
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Exemplars link a metric to a trace, trace ids link the trace to logs, and the same resource attributes link everything to profiles; without those links an investigation becomes timestamp matching.*

**Exemplars** attach a sample trace id to a histogram bucket, so a spike on a dashboard is one click from a real slow request. The **profiles** signal (continuous profiling, such as Pyroscope or Parca, and an OpenTelemetry profiles signal in development as of 2026) answers "which code is burning the CPU" for the same service and time. Consistent resource attributes (`service.name`, `service.version`, `deployment.environment.name`, `k8s.pod.name`) are what make the joins work, so set them once in the collector rather than per service.

### Choosing the stores

| Signal | Common choices | Trade-off |
| --- | --- | --- |
| Metrics | Prometheus for one cluster; Thanos, Grafana Mimir, Cortex or VictoriaMetrics for long-term, highly available and multi-cluster storage; managed equivalents | Cost grows with active series and retention; downsampling and recording rules keep long ranges cheap |
| Logs | Loki (indexes labels only, content in object storage), Elasticsearch or OpenSearch (full-text index), ClickHouse-based stores (columnar, fast group-by on wide events) | Full-text indexes cost more to ingest; label-only indexes cost more to search broadly |
| Traces | Grafana Tempo or Jaeger with object storage, ClickHouse-based stores, vendor backends | Tail sampling decides most of the cost; search by attribute needs an index or columnar store |

Two habits keep queries fast and bills sane: **recording rules** precompute the expensive aggregations that dashboards and alerts use every minute, and **retention tiers** keep raw data briefly and downsampled data for long trends.

### Cardinality, with numbers

The number of series a metric produces is the product of the distinct values of its labels. `http_server_request_duration_seconds` with 40 routes, 5 methods, 6 status codes and a histogram of 12 buckets across 30 pods is 40 × 5 × 6 × 12 × 30 = 432,000 series, before anyone adds a label. Each active series costs memory in the store (a few kilobytes in Prometheus) and money in a hosted backend, which is usually priced per active series. Three levers: remove labels that nobody queries (pod name on an aggregate service metric), bucket values (status class `5xx` instead of each code), and drop or aggregate in the collector before data leaves the cluster. Make the per-team series count a dashboard, and give each team a budget.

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

### Dashboards that answer questions

A dashboard is a tool for a specific question, with an owner. The common layout, top to bottom: the service's SLOs and burn rate; the **RED** signals (rate, errors, duration) per endpoint; the **USE** signals (utilisation, saturation, errors) of the resources it runs on ([12.4](../../12-operations/04-performance-and-capacity/README.md)); then its dependencies. Every panel links somewhere deeper: from a service to its endpoints, from an endpoint to traces (exemplars), from a pod to its logs. Keep them as code (Grafana provisioning with JSON or Jsonnet, Grafonnet, or Perses) in the service's repository so they are reviewed, versioned and recreated with the service, and delete dashboards nobody opened in ninety days.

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

Agent collectors that keep the full trace on one gateway and survive a backend outage:

```yaml
extensions:
  file_storage: { directory: /var/lib/otelcol/queue }     # persistent queue survives restarts
exporters:
  loadbalancing:
    routing_key: traceID                                  # all spans of a trace reach the same gateway
    protocol: { otlp: { tls: { insecure: false } } }
    resolver:
      k8s: { service: otel-gateway.observability }
  otlphttp/metrics:
    endpoint: https://metrics.internal.example.com
    sending_queue: { enabled: true, storage: file_storage, queue_size: 5000 }
    retry_on_failure: { enabled: true, max_elapsed_time: 10m }
processors:
  filter/drop-health:
    error_mode: ignore
    traces:
      span:
        - 'attributes["url.path"] == "/healthz"'          # health checks are noise
  transform/limit-labels:
    metric_statements:
      - context: datapoint
        statements:
          - delete_key(attributes, "k8s.pod.uid")          # unbounded, not queried
```


## Production checklist

- [ ] Services emit OTLP with semantic conventions and `service.name`, version and environment.
- [ ] Collectors run as agents and an autoscaled gateway with memory limits and persistent queues.
- [ ] Metric cardinality is limited and visible per team; unbounded values stay out of labels.
- [ ] Traces are tail-sampled to keep errors and slow requests.
- [ ] Sensitive data is redacted in the pipeline.
- [ ] Telemetry cost is attributed to teams and the pipeline's own health is alerted on separately.
- [ ] Trace context crosses queues and streams; logs carry `trace_id` and `span_id`; latency histograms carry exemplars.
- [ ] Resource attributes (`service.name`, version, environment, pod) are set consistently in the collector.
- [ ] Each team sees its active series count against a budget; recording rules back every dashboard and alert query that runs often.
- [ ] Dashboards are code in the service repository, follow SLO, RED, USE, dependencies, and link to traces and logs; unused ones are deleted.

## Common mistakes

- **User ids in metric labels.** The metrics store falls over or the bill explodes.
- **Direct export from every service to a vendor.** Changing backends or adding redaction means redeploying everything.
- **Head sampling only.** The one failing request you need was dropped.
- **No limits on the collector.** It runs out of memory exactly during a traffic spike.
- **Averaging percentiles.** The mean of per-pod p99s is not the service's p99. Aggregate histograms, then compute.
- **Traces that stop at the queue.** Without `traceparent` on messages, the slowest part of a flow is invisible.
- **Logs without trace ids.** Every investigation becomes matching timestamps across tools.
- **Dashboard sprawl.** Hundreds of unowned dashboards, none of which answers the incident's question.

## Summary

- An agent plus gateway collector pipeline decouples services from backends.
- Control cardinality: bounded labels on metrics, rich detail on traces and events.
- Tail sampling, log tiering and showback keep cost sane.
- The observability pipeline needs its own SLOs and out-of-band monitoring.
- Instrument domain attributes on spans and wide events, propagate context through queues, and use histograms, never averaged percentiles.
- Exemplars, trace ids in logs and shared resource attributes join metrics, traces, logs and profiles.
- Series count is the product of label values; cut labels, bucket values and aggregate in the collector, with a budget per team.
- Pick stores by signal and query pattern; recording rules and retention tiers keep them fast and affordable; dashboards are owned code that answers questions.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Charity Majors, Liz Fong-Jones and George Miranda, *Observability Engineering*, 2nd edition (O'Reilly).
- Alex Hidalgo, *Implementing Service Level Objectives* (O'Reilly, 2020), for the SLO layer that dashboards and alerts should start from.
- Julien Pivotto and Brian Brazil, *Prometheus: Up & Running*, 2nd ed. (O'Reilly, 2023). Labels, cardinality, recording rules and PromQL from Prometheus maintainers.
- [OpenTelemetry Collector documentation](https://opentelemetry.io/docs/collector/) and [semantic conventions](https://opentelemetry.io/docs/specs/semconv/).

### Watch

- [Reliable OpenTelemetry at Scale: No Queue, No Problem](https://www.usenix.org/conference/srecon26americas/presentation/li) (SREcon26 Americas).

### Reference

- [Collector contrib processors](https://github.com/open-telemetry/opentelemetry-collector-contrib/tree/main/processor), including tail sampling and redaction.
- [Prometheus naming and label practices](https://prometheus.io/docs/practices/naming/), [recording rules](https://prometheus.io/docs/practices/rules/) and [histograms and summaries](https://prometheus.io/docs/practices/histograms/).
- [W3C Trace Context](https://www.w3.org/TR/trace-context/) and OpenTelemetry [messaging semantic conventions](https://opentelemetry.io/docs/specs/semconv/messaging/) for traces through queues.
- [Load-balancing exporter](https://github.com/open-telemetry/opentelemetry-collector-contrib/tree/main/exporter/loadbalancingexporter) and the collector's [scaling guide](https://opentelemetry.io/docs/collector/scaling/).
