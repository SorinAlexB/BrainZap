# Exercises: 13.1 Observability: logs, metrics, traces

1. **Easy: RED.** Expose request rate, errors and a latency histogram per route template from the orders service, and graph p50, p95 and p99 in Grafana.
2. **Medium: trace across a queue.** Instrument the orders service and the email worker with OpenTelemetry, propagate context through message headers, and view one trace from `POST /orders` to the email being sent in Jaeger or Tempo.
3. **Medium: correlate.** Put trace IDs in every log line. From a slow trace, jump to its logs; from an error log, open its trace. Describe the steps.
4. **Hard: cardinality budget.** Add a deliberately bad label (raw URL path including IDs) and generate traffic with 100,000 distinct IDs. Measure the number of series and memory in Prometheus, then fix it and measure again.
