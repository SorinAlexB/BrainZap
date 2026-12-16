# 12.1 Observability: logs, metrics, traces

> Track: **Core** · Time: ~20 min · Prerequisites: [3.1 Anatomy of a production service](../../03-backend-services/01-anatomy-of-a-production-service/README.md), [7.5 Communication between services](../../07-architecture/05-communication-between-services/README.md)
>
> You will be able to: instrument a service with OpenTelemetry, choose between logs, metrics and traces for a question, build dashboards with the RED and USE methods, keep cardinality and cost under control, and debug a slow request across services.

## Why this matters

At 3 a.m. the question is never "is the CPU high?" but "why are some checkouts failing for customers in one region since 02:40?". Monitoring tells you that something is wrong; observability lets you ask new questions about why, without shipping new code. In a system of many services, without traces you cannot even tell which service is slow.

## The essentials

### Three signals (and more)

| Signal | What it is | Best for | Watch out for |
| --- | --- | --- | --- |
| Metrics | Numeric time series with labels (counters, gauges, histograms) | Dashboards, alerting, trends; cheap to keep long | High-cardinality labels (user ID) explode cost |
| Logs | Timestamped events, ideally structured | Details of specific events and errors | Volume and cost; unstructured text is hard to query |
| Traces | The path of one request across services, as a tree of timed spans | Finding where time goes and which hop fails | Sampling decisions; propagation must be unbroken |

Profiles (continuous CPU and memory profiling) are increasingly treated as a fourth signal. The signals are most useful when connected: a metric spike links to example traces (exemplars), and every log line carries the trace ID.

### OpenTelemetry

OpenTelemetry (OTel) is the vendor-neutral standard for generating and exporting telemetry: APIs and SDKs for most languages, automatic instrumentation for common frameworks and clients, the OTLP protocol, and the Collector, which receives, processes (batching, sampling, redaction) and exports to any backend. It graduated in the CNCF in 2026 (as of December 2026; traces, metrics and logs are stable). Instrument with OTel and you can change backends (Prometheus and Grafana, Jaeger, Tempo, Loki, Elastic, or commercial vendors) without re-instrumenting.

```mermaid
flowchart LR
  S1[orders + OTel SDK]:::service -->|"OTLP"| C[OTel Collector]:::infra
  S2[payments + OTel SDK]:::service -->|"OTLP"| C
  C -->|"metrics"| M[(Metrics store, e.g. Prometheus)]:::data
  C -->|"spans"| T[(Trace store, e.g. Tempo or Jaeger)]:::data
  C -->|"logs"| L[(Log store, e.g. Loki)]:::data
  M -->|"queries"| G[Dashboards and alerts]:::note
  T -->|"trace links"| G
  L -->|"log search"| G
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Services emit all three signals with one SDK to a collector, which routes them to stores; the vendor-neutral pipe lets you change back ends without touching code.*

### What to measure: three methods

- **RED** for request-driven services (Tom Wilkie): **R**ate, **E**rrors, **D**uration (as a histogram) per endpoint.
- **USE** for resources (Brendan Gregg): **U**tilisation, **S**aturation, **E**rrors for CPU, memory, disk, network, and pools (connection pools, thread pools, queues).
- **Four golden signals** (Google SRE book): latency, traffic, errors, saturation.

Measure latency with **histograms**, so you can compute percentiles across instances. Averages of percentiles are wrong.

### Metrics basics (Prometheus style)

- **Counter**: only goes up (requests, errors); you look at its rate.
- **Gauge**: goes up and down (in-flight requests, queue depth, memory).
- **Histogram**: counts observations in buckets (latency); percentiles are estimated from it.

```text
http_server_request_duration_seconds_bucket{route="/orders/{id}",method="GET",status="200",le="0.1"}
```

Label with **bounded** values: route templates, not raw URLs; status codes, not error messages; never user IDs, order IDs or emails. Each unique label combination is a separate time series.

### Logs

Structured JSON with timestamp, level, service, version, trace ID and span ID, and the event's fields (chapter 3.1). Log events, not chatter. Sample or drop noisy debug logs at the collector. Never log secrets or unnecessary personal data; redact in the collector as a safety net.

### Traces

Each service creates spans for incoming requests, outgoing calls and important internal work, and propagates context (W3C `traceparent`) in HTTP and message headers. Traces show the critical path, fan-out, retries and N+1 patterns. Volume is high, so **sample**: head sampling (decide at the start, say 10%) is cheap; tail sampling in the collector (keep all errors and slow traces, sample the rest) keeps the interesting ones.

### Dashboards and synthetic checks

One overview dashboard per service: RED per endpoint, saturation of its pools and resources, dependencies' error rates and latency, and deploy markers. Add **synthetic checks** (probes that exercise key user journeys from outside every minute) to catch failures even when there is no traffic.

## In practice

Starting the OpenTelemetry Collector and pointing a service at it:

```yaml
# otel-collector.yaml
receivers:
  otlp:
    protocols: { grpc: {}, http: {} }
processors:
  batch: {}
exporters:
  debug: {}                       # replace with your backends' exporters
service:
  pipelines:
    traces:  { receivers: [otlp], processors: [batch], exporters: [debug] }
    metrics: { receivers: [otlp], processors: [batch], exporters: [debug] }
    logs:    { receivers: [otlp], processors: [batch], exporters: [debug] }
```

```bash
docker run --rm -p 4317:4317 -p 4318:4318 \
  -v "$PWD/otel-collector.yaml:/etc/otelcol/config.yaml" otel/opentelemetry-collector:latest
export OTEL_SERVICE_NAME=orders
export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
# then start the service with your language's OTel SDK or auto-instrumentation agent
```

(For production, pin the collector image to a specific version.)

## Production checklist

- [ ] The service is instrumented with OpenTelemetry (auto plus manual spans for key operations).
- [ ] RED metrics per endpoint with latency histograms; USE metrics for pools and resources.
- [ ] Trace context propagates through HTTP and message headers; logs carry trace IDs.
- [ ] Metric labels have bounded cardinality.
- [ ] Logs are structured, redacted, and retained per policy.
- [ ] Tail sampling keeps errors and slow traces.
- [ ] One overview dashboard per service with deploy markers; synthetic checks on key journeys.

## Common mistakes

- **Average latency on dashboards.** Hides the tail; use histograms and percentiles.
- **User IDs as metric labels.** Millions of series and a huge bill.
- **Broken propagation.** One service or queue that drops the trace header splits every trace.
- **Logging everything at INFO.** Costly noise that buries the signal.
- **Dashboards nobody looks at, and no synthetic checks.** You learn of outages from customers.

## Summary

- Metrics for trends and alerts, logs for event details, traces for the path of a request; connect them with trace IDs and exemplars.
- Instrument once with OpenTelemetry and export anywhere through the Collector.
- RED for services, USE for resources, golden signals overall; latency as histograms.
- Keep label cardinality bounded and logs structured and redacted.
- Sample traces smartly; add synthetic checks for key journeys.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Charity Majors, Liz Fong-Jones and George Miranda, *Observability Engineering*, 2nd ed. (O'Reilly). The case for high-cardinality, event-based observability, updated for modern systems.
- Google SRE book, chapter 6, [Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/) (the four golden signals).
- Brendan Gregg, [The USE Method](https://www.brendangregg.com/usemethod.html).
- Benjamin H. Sigelman et al., [Dapper, a Large-Scale Distributed Systems Tracing Infrastructure](https://research.google/pubs/dapper-a-large-scale-distributed-systems-tracing-infrastructure/) (Google, 2010). The paper behind modern tracing.

### Watch

- [CNCF YouTube channel](https://www.youtube.com/@cncf): OpenTelemetry, Prometheus and observability talks from KubeCon and Observability Day.

### Reference

- [OpenTelemetry documentation](https://opentelemetry.io/docs/), including the [Collector](https://opentelemetry.io/docs/collector/) and [semantic conventions](https://opentelemetry.io/docs/specs/semconv/).
- [Prometheus documentation](https://prometheus.io/docs/), especially [instrumentation best practices](https://prometheus.io/docs/practices/instrumentation/) and [histograms and summaries](https://prometheus.io/docs/practices/histograms/).
- [Grafana documentation](https://grafana.com/docs/).
